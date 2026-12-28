import hashlib
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from dataclasses import FrozenInstanceError, asdict, replace
from pathlib import Path
from unittest.mock import patch

import requests

from src.data.generation.v2_messages.approval import ApprovalAuthority, ApprovalError, ApprovalState
from src.data.generation.v2_messages import ollama
from src.data.generation.v2_messages.attempt_ledger import AttemptLedger, LedgerError
from src.data.generation.v2_messages.catalog import ScenarioCatalog, ScenarioDescriptor
from src.data.generation.v2_messages.execution_policy import (
    ContentError, ExecutionPolicy, parse_message, similarity, similarity_at_least,
)
from src.data.generation.v2_messages.executor import (
    GenerationError, GenerationExecutor, create_smoke_executor, reconcile_interrupted,
)
from src.data.generation.v2_messages.ollama import OllamaFailure, _verify_prompt_fit
from src.data.generation.v2_messages.preflight import RealizationPolicy, descriptor_set_sha256
from src.data.generation.v2_messages.readiness import check_smoke_model
from src.data.generation.v2_messages.run_spec import RunSpecification
from src.data.generation.v2_messages.trusted_host import (
    RetryPolicy, ScheduledScenario, SelectionPolicy, TrustedHost, TrustedHostError,
)
from src.data.generation.v2_planner import (
    GenerationPlannerConfig, MessageProfile, PlanCell, build_generation_plan,
)


# Small synthetic limits exercise the boundaries without choosing pilot policy.
POLICY = ExecutionPolicy(
    model="fixture:local", model_sha256="a" * 64, runtime_version="1.2.3",
    short_max=42, long_max=60, safety_ceiling=70, long_overflow="warn",
    short_tokens=40, long_tokens=80, context_tokens=1024, max_response_bytes=4096,
    connect_timeout=1, request_timeout=3, max_transport_retries=2,
    max_ambiguous_redispatches=1, max_physical_requests=3,
    max_consecutive_failures=4, near_duplicate_threshold=0.8,
)
MESSAGE = "What is the salary for a nurse?"
TAG = dict(name=POLICY.model, digest=POLICY.model_sha256, size=1234, details={"format": "gguf"})


def reply(content, reason="stop"):
    return {
        "done": True, "done_reason": reason, "model": POLICY.model,
        "message": {"role": "assistant", "content": content},
    }


def message(text=MESSAGE):
    return reply(json.dumps({"text": text}))


class Response:
    def __init__(self, data):
        self.status_code = data if type(data) is int else 200
        self.data = data

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def iter_content(self, size):
        yield self.data if type(self.data) is bytes else json.dumps(self.data).encode()


class PromptFitHoldTests(unittest.TestCase):
    def test_chat_fails_before_dispatch_without_bypassing_prompt_fit_hold(self):
        model = ollama.LocalModel("fixture:local", "a" * 64, "1.2.3", "fixture", 2048, ("completion",))
        with (
            patch.object(ollama, "_installed", return_value=model),
            patch.object(requests.Session, "request", side_effect=AssertionError("network request")) as request,
        ):
            with self.assertRaisesRegex(OllamaFailure, "PROMPT_FIT_UNVERIFIED"):
                ollama.chat(POLICY, b"{}", lambda: None)
            request.assert_not_called()

    def test_writing_systems_are_exclusive_and_arabizi_is_latin(self):
        for text, expected in (
            ("كم راتب الممرض؟ ٣", "arabic_script"), ("What is the salary?", "latin_script"),
            ("kam ra7 yekoon el ratab?", "latin_script"), ("شو راتب الـ nurse؟", "mixed_arabic_latin"),
            ("Сколько?", "other"), ("ممرض nurse 医", "other"), ("ممرض 医", "other"),
            ("Сколько? Salary?", "other"),
        ):
            for target in ("arabic_script", "latin_script", "mixed_arabic_latin", "other"):
                with self.subTest(text=text, target=target):
                    raw = json.dumps({"text": text})
                    if expected == target:
                        self.assertEqual(parse_message(raw, POLICY, "short", target)[0], text)
                    else:
                        with self.assertRaisesRegex(ContentError, "SCRIPT"):
                            parse_message(raw, POLICY, "short", target)


class ExecutionTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.authority = ApprovalAuthority.create(self.root / "approval.sqlite3")
        self.path = self.root / "attempts.sqlite3"
        self.ledger = AttemptLedger.create(self.path)
        self.responses = []
        self.bodies = []
        self.tag = TAG.copy()
        self.version = POLICY.runtime_version
        self.show = {
            "model_info": {"general.architecture": "fixture", "fixture.context_length": 2048},
            "template": "{{ .Messages }}", "capabilities": ["completion"], "details": {"format": "gguf"},
        }
        self.http = self.enterContext(patch.object(
            requests.Session, "request", autospec=True, side_effect=self.request,
        ))
        self.fit_guard = self.enterContext(patch(
            "src.data.generation.v2_messages.ollama._verify_prompt_fit", return_value=None,
        ))

    def request(self, session, method, url, **kwargs):
        self.assertFalse(session.trust_env)
        self.assertFalse(kwargs["allow_redirects"])
        self.assertEqual(kwargs["timeout"], (1, 3))
        if url == "http://127.0.0.1:11434/api/version":
            self.assertEqual(method, "GET")
            return Response({"version": self.version})
        if url == "http://127.0.0.1:11434/api/show":
            self.assertEqual(method, "POST")
            self.assertEqual(json.loads(kwargs["data"]), {"model": POLICY.model})
            return Response(self.show)
        if method == "GET":
            self.assertEqual(url, "http://127.0.0.1:11434/api/tags")
            return Response({"models": [self.tag]})
        self.assertEqual((method, url), ("POST", "http://127.0.0.1:11434/api/chat"))
        self.bodies.append(kwargs["data"])
        response = self.responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        if callable(response):
            response = response()
        return Response(response)

    def setup_run(self, policy=POLICY, *, name="run", count=1, attempts=3, alternatives=2, length="short",
                  activate=True, target_split="train"):
        profile = MessageProfile("english", "not_applicable", "latin_script", "standard_english")
        cell = PlanCell(count, profile, ("neutral",), ("ask_salary",), ("question",), length, 1)
        plan = build_generation_plan(GenerationPlannerConfig(count, 12, (cell,)))
        catalog = ScenarioCatalog((
            ScenarioDescriptor("goal", "objective", "ask_salary"),
            ScenarioDescriptor("entry", "stage", "first_job"),
            ScenarioDescriptor("mid", "stage", "mid_career"),
            ScenarioDescriptor("late", "stage", "late_career"),
        ))
        selection = SelectionPolicy(tuple(
            ScheduledScenario(
                f"work-{n}", f"plan-item-{n:06d}", ("goal", "entry"),
                (("goal", "mid"), ("goal", "late"))[:alternatives],
            )
            for n in range(1, count + 1)
        ))
        self.retry = RetryPolicy(attempts, execution=policy)
        self.spec = RunSpecification(
            run_id=name, plan_sha256=plan.plan_sha256, scenario_catalog_sha256=catalog.scenario_catalog_sha256,
            descriptor_set_sha256=descriptor_set_sha256(()), realization_policy_sha256=RealizationPolicy().sha256,
            selection_policy_sha256=selection.sha256, retry_policy_sha256=self.retry.sha256,
            target_split=target_split,
        )
        self.receipt = self.authority.approve(self.spec, expires_at=2**62)
        self.inputs = dict(
            authority=self.authority, run_id=name, plan=plan, catalog=catalog, realization_policy=RealizationPolicy(),
            selection_policy=selection, retry_policy=self.retry,
        )
        if not activate:
            return
        self.host, self.executor = create_smoke_executor(
            **self.inputs, work_item_id="work-1", ledger=self.ledger,
        )
        self.http.reset_mock()
        self.work = self.host.next_request()

    def execute(self, *responses):
        self.responses.extend(responses)
        return self.executor.execute(self.work)

    def smoke_check(self, **overrides):
        inputs = dict(authority=self.authority, run_id=self.spec.run_id, work_item_id="work-1",
                      operator_json=self.retry.to_json(),
                      schedule_json=self.inputs["selection_policy"].to_json())
        return check_smoke_model(**{**inputs, **overrides})

    def test_operator_config_requires_every_limit_and_canonical_wire(self):
        config = RetryPolicy(3, execution=POLICY)
        wire = config.to_json()
        restored = RetryPolicy.from_json(wire)
        self.assertEqual(restored, config)
        self.assertEqual(restored.sha256, config.sha256)
        for field in asdict(POLICY):
            body = json.loads(wire)
            del body["payload"]["execution"][field]
            with self.subTest(field=field), self.assertRaises(ValueError):
                RetryPolicy.from_json(json.dumps(body, sort_keys=True, separators=(",", ":")))
        for bad in (
            wire + " ", wire.replace("config-v1", "config-v2"), wire.replace('"max_content_attempts":3', ''),
            wire.replace('"short_tokens":40', '"short_tokens":40,"short_tokens":40'),
            wire.replace('"model":', '"approved":true,"model":'),
        ):
            with self.assertRaises(ValueError):
                RetryPolicy.from_json(bad)
        for changes in ({"runtime_version": ""}, {"runtime_version": "latest"}, {"long_tokens": 39},
                        {"request_timeout": 10**40}, {"safety_ceiling": 10**40}):
            with self.assertRaises(ValueError):
                replace(POLICY, **changes)
        for instance in (restored, restored.execution):
            with self.assertRaises(FrozenInstanceError):
                instance.__init__(**asdict(instance))
            with self.assertRaises(FrozenInstanceError):
                instance.__setstate__([])

    def test_metadata_check_does_not_activate_or_send_chat(self):
        self.setup_run(replace(POLICY, max_physical_requests=3), activate=False)
        report = self.smoke_check()
        self.assertEqual(report.status, "MODEL_VERIFIED")
        self.assertEqual(report.run_spec_sha256, self.spec.run_spec_sha256)
        self.assertEqual(report.model.runtime_version, POLICY.runtime_version)
        self.assertEqual(report.model.digest, POLICY.model_sha256)
        self.assertEqual(report.model.capabilities, ("completion",))
        self.assertEqual(report.model.context_tokens, 2048)
        self.assertEqual(self.bodies, [])
        self.assertEqual(self.authority.lookup("run")[1], ApprovalState.APPROVED)
        self.assertEqual(self.ledger.history(), ())

    def test_smoke_guard_before_http(self):
        self.setup_run(replace(POLICY, max_physical_requests=4), activate=False)
        self.assertEqual(self.smoke_check().status, "SMOKE_REQUEST_CAP_EXCEEDED")
        self.assertEqual(self.smoke_check(work_item_id="different").status, "SINGLE_AUTHORIZED_ITEM_REQUIRED")
        self.assertEqual(self.smoke_check(schedule_json="{}").status, "INVALID_OPERATOR_CONFIG_OR_SCHEDULE")
        self.assertEqual(self.smoke_check(operator_json="").status, "INVALID_OPERATOR_CONFIG_OR_SCHEDULE")
        changed = replace(self.retry, execution=replace(POLICY, request_timeout=5))
        self.assertEqual(self.smoke_check(operator_json=changed.to_json()).status, "APPROVED_POLICY_MISMATCH")
        self.assertEqual(self.smoke_check(schedule_json=self.inputs["selection_policy"].to_json().replace(
            '"mid"', '"other"')).status, "APPROVED_POLICY_MISMATCH")
        self.authority.revoke(self.receipt)
        self.assertEqual(self.smoke_check().status, "APPROVAL_OR_CONFIGURATION_INVALID")
        self.http.assert_not_called()

    def test_approval_lost_while_reading_model_metadata(self):
        self.setup_run(replace(POLICY, max_physical_requests=3), activate=False)

        def revoke_on_show(session, method, url, **kwargs):
            if url.endswith("/show"):
                self.authority.revoke(self.receipt)
            return self.request(session, method, url, **kwargs)

        self.http.side_effect = revoke_on_show
        self.assertEqual(self.smoke_check().status, "APPROVAL_OR_CONFIGURATION_INVALID")
        self.assertFalse(self.bodies)

    def test_unverified_model_capability_or_version_blocks_dispatch(self):
        original = self.show
        for index, (changes, version, status) in enumerate((
            ({}, "1.2.4", "RUNTIME_VERSION_MISMATCH"),
            ({"template": ""}, POLICY.runtime_version, "UNVERIFIED_CHAT_CAPABILITIES"),
            ({"capabilities": ["embedding"]}, POLICY.runtime_version, "UNVERIFIED_CHAT_CAPABILITIES"),
            ({"remote_host": "remote"}, POLICY.runtime_version, "UNVERIFIED_CHAT_CAPABILITIES"),
            ({"model_info": {"general.architecture": "fake", "fake.context_length": 33}},
             POLICY.runtime_version, "UNVERIFIED_CONTEXT_WINDOW"),
        )):
            self.show, self.version = original, POLICY.runtime_version
            self.setup_run(name=f"cap-{index}")
            self.show, self.version = {**original, **changes}, version
            with self.subTest(status=status), self.assertRaisesRegex(GenerationError, status):
                self.execute()
            self.assertEqual(self.ledger.history()[-1]["kind"], "FATAL")
        self.assertEqual(self.bodies, [])

    def test_unverified_rendered_prompt_fit_blocks_generation(self):
        self.fit_guard.side_effect = _verify_prompt_fit
        self.setup_run()
        with self.assertRaisesRegex(GenerationError, "PROMPT_FIT_UNVERIFIED"):
            self.execute(message())
        self.assertEqual(self.bodies, [])
        self.assertEqual(self.ledger.history()[-1]["diagnostic"], "PROMPT_FIT_UNVERIFIED")
        self.assertEqual(self.authority.lookup("run")[1], ApprovalState.FAILED)

    def test_smoke_rejects_multiple_items_before_activation(self):
        self.setup_run(count=2, activate=False)
        with self.assertRaisesRegex(GenerationError, "SINGLE_AUTHORIZED_ITEM_REQUIRED"):
            create_smoke_executor(**self.inputs, work_item_id="work-1", ledger=self.ledger)
        self.assertEqual(self.authority.lookup("run")[1], ApprovalState.APPROVED)
        self.assertEqual(self.ledger.history(), ())

    def test_smoke_requires_readiness_scope_and_exact_work_item(self):
        self.setup_run(activate=False, target_split=None)
        with self.assertRaisesRegex(GenerationError, "NON_TEST_SCOPE_REQUIRED"):
            create_smoke_executor(**self.inputs, work_item_id="work-1", ledger=self.ledger)
        self.assertEqual(self.authority.lookup("run")[1], ApprovalState.APPROVED)
        self.http.assert_not_called()
        self.setup_run(name="scoped", activate=False)
        with self.assertRaisesRegex(GenerationError, "SINGLE_AUTHORIZED_ITEM_REQUIRED"):
            create_smoke_executor(**self.inputs, work_item_id="not-approved", ledger=self.ledger)
        self.assertEqual(self.authority.lookup("scoped")[1], ApprovalState.APPROVED)
        self.http.assert_not_called()

    def test_smoke_rejects_over_budget_and_model_readiness_failure(self):
        self.setup_run(replace(POLICY, max_physical_requests=4), activate=False)
        with self.assertRaisesRegex(GenerationError, "SMOKE_REQUEST_CAP_EXCEEDED"):
            create_smoke_executor(**self.inputs, work_item_id="work-1", ledger=self.ledger)
        self.assertEqual(self.authority.lookup("run")[1], ApprovalState.APPROVED)
        self.http.assert_not_called()
        self.setup_run(name="unready", activate=False)
        self.tag = {**TAG, "digest": "b" * 64}
        with self.assertRaisesRegex(GenerationError, "LOCAL_MODEL_MISMATCH"):
            create_smoke_executor(**self.inputs, work_item_id="work-1", ledger=self.ledger)
        self.assertEqual(self.authority.lookup("unready")[1], ApprovalState.APPROVED)
        self.assertFalse(self.bodies)

    def test_smoke_denies_direct_executor_and_caps_physical_requests(self):
        self.setup_run()
        with self.assertRaisesRegex(GenerationError, "smoke-only"):
            GenerationExecutor(self.host, self.ledger)
        with self.assertRaises(GenerationError):
            self.execute(503, 503, 503, message())
        self.assertEqual(len(self.bodies), 3)
        self.assertEqual(self.authority.lookup("run")[1], ApprovalState.FAILED)
        with self.assertRaises((ApprovalError, TrustedHostError)):
            self.executor.execute(self.work)

    def test_readiness_lost_after_activation_retires_approval(self):
        self.setup_run(activate=False)
        with patch(
            "src.data.generation.v2_messages.executor.ollama.inspect_local",
            side_effect=OllamaFailure("LOCAL_MODEL_MISMATCH"),
        ):
            with self.assertRaisesRegex(GenerationError, "LOCAL_MODEL_MISMATCH"):
                create_smoke_executor(**self.inputs, work_item_id="work-1", ledger=self.ledger)
        self.assertEqual(self.authority.lookup("run")[1], ApprovalState.FAILED)
        self.assertEqual(self.ledger.history(), ())
        self.assertFalse(self.bodies)

    def test_setup_surfaces_failure_to_retire_approval(self):
        self.setup_run(activate=False)
        with (
            patch("src.data.generation.v2_messages.executor.ollama.inspect_local",
                  side_effect=OllamaFailure("LOCAL_MODEL_MISMATCH")),
            patch.object(ApprovalAuthority, "fail", side_effect=ApprovalError("registry unavailable")),
        ):
            with self.assertRaisesRegex(ApprovalError, "registry unavailable"):
                create_smoke_executor(**self.inputs, work_item_id="work-1", ledger=self.ledger)
        self.assertEqual(self.authority.lookup("run")[1], ApprovalState.ACTIVE)
        self.assertIsNone(reconcile_interrupted(self.authority, self.ledger, "run"))
        self.assertEqual(self.authority.lookup("run")[1], ApprovalState.FAILED)

    def test_tampered_replacement_order_fails_before_chat(self):
        from src.data.generation.v2_messages import attempt_ledger
        self.setup_run()
        append = attempt_ledger._append

        def substitute(db, seq, previous, event):
            event["selection_policy_json"] = event["selection_policy_json"].replace('"mid"', '"other"')
            return append(db, seq, previous, event)

        with patch.object(attempt_ledger, "_append", side_effect=substitute), self.assertRaises(LedgerError):
            self.execute(message())
        with self.assertRaises(LedgerError):
            AttemptLedger(self.path)
        self.assertFalse(self.bodies)

    def test_text_only_end_to_end_persistence_and_evidence(self):
        self.setup_run()
        self.assertEqual(self.execute(message()), MESSAGE)
        self.assertEqual(self.authority.lookup("run")[1], ApprovalState.COMPLETED)
        start, end = AttemptLedger(self.path).history()
        self.assertEqual(start["request"], asdict(self.work))
        self.assertEqual(start["approval_id"], self.receipt.approval_id)
        self.assertEqual(start["execution"]["run_spec_sha256"], self.spec.run_spec_sha256)
        self.assertEqual(start["execution"]["retry_policy_sha256"], self.retry.sha256)
        self.assertEqual(start["policy"], asdict(POLICY))
        self.assertEqual(start["prompt_sha256"], hashlib.sha256(start["prompt"].encode()).hexdigest())
        self.assertEqual(start["request_sha256"], hashlib.sha256(self.bodies[0]).hexdigest())
        self.assertEqual(end["attempt_id"], start["attempt_id"])
        self.assertEqual((end["kind"], end["text"], end["normalized"]), ("ACCEPTED", MESSAGE, MESSAGE))
        body = json.loads(self.bodies[0])
        self.assertEqual(body["messages"][0]["content"], start["prompt"])
        self.assertIn("first_job", start["prompt"])
        self.assertIn("ask_salary", start["prompt"])
        self.assertNotIn("mid_career", start["prompt"])
        self.assertEqual(set(body["format"]["properties"]), {"text"})
        self.assertFalse(body["format"]["additionalProperties"])
        self.assertFalse(body["stream"])
        self.assertEqual(body["options"]["num_predict"], POLICY.short_tokens)
        self.assertEqual(body["options"]["num_ctx"], POLICY.context_tokens)

    def test_transport_retry_reuses_identical_bytes_and_selection(self):
        self.setup_run()
        self.assertEqual(self.execute(requests.ConnectTimeout(), 503, message()), MESSAGE)
        self.assertEqual(self.bodies, [self.bodies[0]] * 3)
        events = self.ledger.history()
        self.assertEqual([r["kind"] for r in events[1::2]], ["TRANSPORT", "TRANSPORT", "ACCEPTED"])
        for start in events[::2]:
            self.assertEqual(start["execution"], events[0]["execution"])
            self.assertEqual(start["prompt"], events[0]["prompt"])
        self.assertEqual(len({start["attempt_id"] for start in events[::2]}), 3)

    def test_unknown_completion_is_separately_bounded(self):
        self.setup_run()
        with self.assertRaisesRegex(GenerationError, "Unknown completion"):
            self.execute(requests.ReadTimeout(), requests.ConnectionError(), message())
        self.assertEqual(len(self.bodies), 2)
        self.assertEqual(self.bodies[0], self.bodies[1])
        self.assertEqual([r["kind"] for r in self.ledger.history()[1::2]], ["UNKNOWN", "UNKNOWN"])
        self.assertEqual(self.authority.lookup("run")[1], ApprovalState.FAILED)

    def test_recovery_reuses_body_without_consuming_content_budget(self):
        self.setup_run(attempts=1)
        self.assertEqual(self.execute(requests.ReadTimeout(), message()), MESSAGE)
        first, unknown, second, accepted = self.ledger.history()
        self.assertEqual((unknown["kind"], accepted["kind"]), ("UNKNOWN", "ACCEPTED"))
        self.assertEqual(first["execution"], second["execution"])
        self.assertEqual(second["ambiguous"], 1)
        self.assertEqual(self.bodies[0], self.bodies[1])

    def test_replacement_survives_transport_retry(self):
        self.setup_run()
        self.assertEqual(self.execute(reply("{}"), requests.ConnectTimeout(), message()), MESSAGE)
        first, _, second, _, third, _ = self.ledger.history()
        self.assertNotEqual(first["request_sha256"], second["request_sha256"])
        self.assertEqual(second["execution"], third["execution"])
        self.assertEqual(self.bodies[1], self.bodies[2])

    def test_malformed_truncated_and_replacement_selection_provenance(self):
        self.setup_run()
        self.assertEqual(self.execute(reply("not json"), reply("partial", "length"), message()), MESSAGE)
        events = self.ledger.history()
        self.assertEqual([e["diagnostic"] for e in events[1::2]], ["MALFORMED_JSON", "TRUNCATED", "OK"])
        self.assertEqual(len({e["execution"]["selection_record_sha256"] for e in events[::2]}), 3)
        for i, stage in enumerate(("entry", "mid", "late")):
            start = events[i * 2]
            execution = start["execution"]
            self.assertEqual(execution["content_attempt_number"], i + 1)
            self.assertEqual(execution["scenario"]["selected_dimension_ids"], ["goal", stage])
            self.assertEqual(execution["scenario"]["selection_policy_sha256"], self.spec.selection_policy_sha256)
            self.assertEqual(execution["verified_item"], events[0]["execution"]["verified_item"])
            if i:
                directives = execution["retry_directives"]
                self.assertEqual(directives[0]["source_attempt_id"], events[i * 2 - 1]["attempt_id"])
                self.assertEqual(directives[0]["source_diagnostic_code"], events[i * 2 - 1]["diagnostic"])
                self.assertEqual(directives[1]["code"], "SELECT_ALTERNATE_COMPATIBLE_SCENARIO")
                self.assertNotIn("not json", start["prompt"])
        self.assertIn("mid_career", events[2]["prompt"])
        self.assertIn("late_career", events[4]["prompt"])

    def test_content_retry_never_invents_an_alternative(self):
        self.setup_run(alternatives=0)
        with self.assertRaisesRegex(GenerationError, "No approved replacement"):
            self.execute(reply("{}"), message())
        self.assertEqual(len(self.bodies), 1)
        self.assertEqual(self.ledger.history()[1]["diagnostic"], "INVALID_SHAPE")

    def test_independent_retry_limits(self):
        for index, (changes, attempts, failures, reason) in enumerate((
            (dict(max_transport_retries=0), 3, [503], "Transport retry"),
            (dict(max_consecutive_failures=2), 3, [503, 503], "Infrastructure"),
            (dict(max_physical_requests=2), 3, [503, reply("{}")], "Physical request"),
            ({}, 1, [message("كيف الرواتب؟")], "Content attempt"),
            (dict(max_ambiguous_redispatches=0), 3, [requests.ReadTimeout()], "Unknown completion"),
        )):
            with self.subTest(reason=reason):
                self.setup_run(replace(POLICY, **changes), attempts=attempts, name=f"budget-{index}")
                self.responses.clear()
                self.bodies.clear()
                with self.assertRaisesRegex(GenerationError, reason):
                    self.execute(*failures, message())
                self.assertEqual(len(self.bodies), len(failures))

    def test_invalid_settings_and_legacy_policy_remain_closed(self):
        with self.assertRaises(ValueError):
            RetryPolicy(execution=POLICY)
        for fields in (
            {"model": "provider:cloud"}, {"model": "missing-tag"}, {"model_sha256": "bad"},
            {"connect_timeout": 0}, {"short_max": 61}, {"long_max": 80}, {"short_tokens": 1024},
            {"max_transport_retries": True}, {"max_ambiguous_redispatches": 6},
        ):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                replace(POLICY, **fields)
        with self.assertRaisesRegex(GenerationError, "Execution policy was not approved"):
            self.setup_run(None)
        self.http.assert_not_called()

    def test_changed_limits_and_alternatives_invalidate_approval(self):
        self.setup_run()
        with self.assertRaises(ValueError):
            ScheduledScenario("work", "plan", ("a", "b"), (("b", "a"),))
        self.assertNotEqual(replace(self.retry, execution=replace(POLICY, long_tokens=81)).sha256,
                            self.spec.retry_policy_sha256)
        object.__setattr__(self.host._retry.execution, "long_tokens", 81)
        with self.assertRaises(TrustedHostError):
            self.execute()
        self.http.assert_not_called()
        self.assertEqual(self.ledger.history(), ())

    def test_long_completion_budget_and_diagnostic(self):
        self.setup_run(length="long")
        original = "a" * 61
        self.assertEqual(self.execute(message(original)), original)
        self.assertEqual(json.loads(self.bodies[0])["options"]["num_predict"], POLICY.long_tokens)
        self.assertEqual(self.ledger.history()[-1]["warnings"], ["LONG_OVERFLOW"])

    def test_legacy_hashes_preserved(self):
        def digest(domain, payload):
            raw = json.dumps({"domain": domain, "payload": payload}, sort_keys=True, separators=(",", ":"))
            return hashlib.sha256(raw.encode()).hexdigest()

        policy = SelectionPolicy((ScheduledScenario("work", "item", ("a",)),))
        self.assertEqual(policy.sha256, digest("scnlu-v2-fixed-selection-policy-v1", {
            "schedule": [{"work_item_id": "work", "plan_item_id": "item", "descriptor_ids": ["a"]}],
        }))
        self.assertEqual(RetryPolicy().sha256, digest("scnlu-v2-retry-policy-v1", {"max_content_attempts": 1}))

    def test_strict_parse_rejects_duplicates_wrappers_controls_and_annotations(self):
        for raw in (
            "{}", "null", "[]", r'{"text":"a","te\u0078t":"b"}', '{"text":null}',
            '{"text":true}', '{"text":"ok","slots":[]}', '{"text":"ok"} trailing',
            '{"text":"ok"}{"text":"other"}', '{"text":NaN}', r'{"text":"a\ud800"}',
        ):
            with self.subTest(raw=raw), self.assertRaises(ContentError):
                parse_message(raw, POLICY, "short", "latin_script")
        for text in ("", " ", " test", "two\nmessages", "a\u0000b", "aa\u202eb",
                     "ـَ", "123!", "<think>hello</think>", '[{"text":"other"}]', "slots: nurse"):
            with self.subTest(text=text), self.assertRaises(ContentError):
                parse_message(json.dumps({"text": text}), POLICY, "short", None)

    def test_original_code_points_and_normalization_boundaries(self):
        for size, length, accepted in (
            (1, "short", True), (42, "short", True), (43, "short", False), (42, "long", False),
            (43, "long", True), (60, "long", True), (61, "long", True), (70, "long", True),
            (71, "long", False),
        ):
            original = "é" + "🎓" * (size - 1)
            raw = json.dumps({"text": original})
            with self.subTest(size=size, length=length):
                if not accepted:
                    with self.assertRaisesRegex(ContentError, "LENGTH"):
                        parse_message(raw, POLICY, length, "latin_script")
                else:
                    text, normalized, warnings = parse_message(raw, POLICY, length, "latin_script")
                    self.assertEqual(text, original)
                    self.assertTrue(normalized.startswith("e"))
                    self.assertEqual(bool(warnings), size > 60)
        with self.assertRaisesRegex(ContentError, "LENGTH"):
            parse_message(json.dumps({"text": "a" * 61}), replace(POLICY, long_overflow="reject"), "long", None)

    def test_exact_normalized_duplicate_and_warning_only_near_match(self):
        self.setup_run()
        self.execute(message("Nurse salary in Montréal?"))
        self.setup_run(name="run-2")
        final = "Nurse salary in Montreal!"
        self.assertEqual(self.execute(
            message("Nurse salary in Montréal?"), message("Nurse salary in Montreal?"), message(final),
        ), final)
        events = self.ledger.history()
        self.assertEqual([e["diagnostic"] for e in events[1::2]],
                         ["OK", "EXACT_DUPLICATE", "NORMALIZED_DUPLICATE", "OK"])
        self.assertEqual(events[-1]["warnings"], ["NEAR_DUPLICATE"])

    def test_bounded_similarity_matches_full_ratio_and_skips_impossible_matches(self):
        examples = ("", "a", "aaaaabbbbb", "aaaaaccccc", "abc", "cab", "أهلاً", "hello world")
        for existing in examples:
            for candidate in examples:
                for threshold in (0.25, 0.5, 0.8, 1.0):
                    with self.subTest(existing=existing, candidate=candidate, threshold=threshold):
                        self.assertEqual(
                            similarity_at_least(existing, candidate, threshold),
                            similarity(existing, candidate) >= threshold,
                        )
        with patch("difflib.SequenceMatcher.ratio", side_effect=AssertionError("full comparison")):
            self.assertFalse(similarity_at_least("a" * 100 + "b" * 100, "a" * 100 + "c" * 100, 0.8))

    def test_missing_or_changed_model_never_sends_a_prompt(self):
        for index, changes in enumerate((
            {"name": "other:local"}, {"digest": "b" * 64}, {"remote_host": "remote"}, {"size": 0},
        )):
            self.tag = TAG.copy()
            self.setup_run(name=f"model-{index}")
            self.tag = {**TAG, **changes}
            with self.subTest(changes=changes), self.assertRaises(GenerationError):
                self.execute()
        self.assertFalse(self.bodies)

    def test_model_change_during_generation_blocks_output(self):
        self.setup_run()

        def changed():
            self.tag["digest"] = "c" * 64
            return message()

        with self.assertRaisesRegex(GenerationError, "MODEL_RECHECK_FAILED"):
            self.execute(changed)
        self.assertEqual(self.ledger.history()[-1]["kind"], "FATAL")

    def test_rehashed_start_with_different_request_fails_independent_check(self):
        self.setup_run()
        from src.data.generation.v2_messages import attempt_ledger
        append = attempt_ledger._append

        def inconsistent_start(db, seq, previous, event):
            return append(db, seq, previous, {**event, "request_sha256": "0" * 64})

        with patch.object(attempt_ledger, "_append", side_effect=inconsistent_start):
            with self.assertRaises(LedgerError):
                self.execute(message())
        self.assertEqual(self.bodies, [])
        with self.assertRaisesRegex(LedgerError, "Invalid execution evidence"):
            self.ledger.recover_interrupted()

    def test_rebinding_execution_cannot_hide_changed_item_or_decision(self):
        from src.data.generation.v2_messages.attempt_ledger import _check_start
        from src.data.generation.v2_messages.integrity import _digest

        self.setup_run()
        self.execute(message())
        for record, field, value in (
            ("verified_item", "canonical_item_json", "{}"),
            ("realization", "descriptor_set_sha256", "0" * 64),
        ):
            with self.subTest(record=record):
                start = self.ledger.history()[0]
                execution = start["execution"]
                execution[record][field] = value
                del execution["execution_binding_sha256"]
                execution["execution_binding_sha256"] = _digest({
                    "domain": "scnlu-v2-execution-binding-v1",
                    "approval_id": start["approval_id"], "payload": execution,
                })
                with self.assertRaisesRegex(LedgerError, "Invalid execution evidence"):
                    _check_start(start, [])

    def test_bad_ollama_envelopes_and_redirect_are_terminal(self):
        for index, invalid in enumerate((
            b"invalid", 302, 400, dict(message(), model="other"), dict(message(), done=False),
            {"error": "failure"}, b"x" * (POLICY.max_response_bytes + 1),
        )):
            self.setup_run(name=f"invalid-{index}")
            with self.subTest(index=index), self.assertRaises(GenerationError):
                self.execute(invalid)
            self.assertEqual(self.ledger.history()[-1]["kind"], "FATAL")

    def test_crash_is_durable_and_recovery_never_replays(self):
        self.setup_run()
        with self.assertRaises(KeyboardInterrupt):
            self.execute(KeyboardInterrupt())
        reopened = AttemptLedger(self.path)
        start, = reopened.history()
        self.assertEqual(reopened.recover_interrupted(), start["attempt_id"])
        self.assertIsNone(reopened.recover_interrupted())
        self.assertEqual(reopened.history()[-1]["kind"], "INTERRUPTED")
        with self.assertRaises(ApprovalError):
            TrustedHost(**self.inputs)
        with self.assertRaises(LedgerError):
            self.execute(message())
        self.assertEqual(len(self.bodies), 1)

    def test_reconciliation_retires_authority_before_sealing_orphan(self):
        self.setup_run()
        with self.assertRaises(KeyboardInterrupt):
            self.execute(KeyboardInterrupt())
        attempt = self.ledger.history()[0]["attempt_id"]
        self.assertEqual(reconcile_interrupted(self.authority, self.ledger, "run"), attempt)
        self.assertEqual(self.authority.lookup("run")[1], ApprovalState.FAILED)
        self.assertEqual(self.ledger.history()[-1]["kind"], "INTERRUPTED")
        self.assertIsNone(reconcile_interrupted(self.authority, self.ledger, "run"))
        with self.assertRaises(ApprovalError):
            self.executor.execute(self.work)

    def test_reconciliation_retires_activated_run_without_attempt(self):
        self.setup_run()
        self.assertIsNone(reconcile_interrupted(self.authority, self.ledger, "run"))
        self.assertEqual(self.authority.lookup("run")[1], ApprovalState.FAILED)
        self.assertEqual(self.ledger.history(), ())
        with self.assertRaises(ApprovalError):
            self.executor.execute(self.work)

    def test_reconciliation_never_adopts_accepted_unpublished_result(self):
        self.setup_run()
        with patch.object(ApprovalAuthority, "complete", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.execute(message())
        with self.assertRaisesRegex(TrustedHostError, "through the executor"):
            self.host.complete()
        self.assertEqual(self.authority.lookup("run")[1], ApprovalState.ACTIVE)
        self.assertIsNone(reconcile_interrupted(self.authority, self.ledger, "run"))
        self.assertEqual(self.authority.lookup("run")[1], ApprovalState.FAILED)
        with self.assertRaises(TrustedHostError):
            self.host.complete()

    def test_interruption_after_registry_commit_never_republishes(self):
        self.setup_run()
        complete = ApprovalAuthority.complete

        def interrupt_after_commit(authority, active):
            complete(authority, active)
            raise KeyboardInterrupt()

        with patch.object(ApprovalAuthority, "complete", interrupt_after_commit):
            with self.assertRaises(KeyboardInterrupt):
                self.execute(message())
        self.assertEqual(self.authority.lookup("run")[1], ApprovalState.COMPLETED)
        self.assertEqual(self.ledger.history()[-1]["kind"], "ACCEPTED")
        with self.assertRaisesRegex(GenerationError, "Completed run"):
            reconcile_interrupted(self.authority, self.ledger, "run")
        with self.assertRaises((ApprovalError, TrustedHostError)):
            self.executor.execute(self.work)

    def test_reconciliation_can_resume_after_retiring_authority(self):
        self.setup_run()
        with self.assertRaises(KeyboardInterrupt):
            self.execute(KeyboardInterrupt())
        with patch.object(AttemptLedger, "recover_interrupted", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                reconcile_interrupted(self.authority, self.ledger, "run")
        self.assertEqual(self.authority.lookup("run")[1], ApprovalState.FAILED)
        self.assertEqual(len(self.ledger.history()), 1)
        self.assertIsNotNone(reconcile_interrupted(self.authority, self.ledger, "run"))
        self.assertEqual(self.ledger.history()[-1]["kind"], "INTERRUPTED")

    def test_reconciliation_rejects_another_runs_pending_attempt(self):
        self.setup_run()
        with self.assertRaises(KeyboardInterrupt):
            self.execute(KeyboardInterrupt())
        other = replace(self.spec, run_id="other")
        self.authority.approve(other, expires_at=2**62)
        with self.assertRaisesRegex(GenerationError, "another approval"):
            reconcile_interrupted(self.authority, self.ledger, "other")
        self.assertEqual(self.authority.lookup("other")[1], ApprovalState.APPROVED)
        self.assertEqual(len(self.ledger.history()), 1)

    def test_atomic_outcome_and_recovery_on_storage_failure(self):
        self.setup_run()
        from src.data.generation.v2_messages import attempt_ledger
        append = attempt_ledger._append

        def interrupt(db, seq, previous, event):
            digest = append(db, seq, previous, event)
            if event["kind"] == "ACCEPTED":
                raise RuntimeError("before commit")
            return digest

        with patch.object(attempt_ledger, "_append", side_effect=interrupt):
            with self.assertRaisesRegex(RuntimeError, "before commit"):
                self.execute(message())
        self.assertEqual(len(self.ledger.history()), 1)
        self.assertIsNotNone(self.ledger.recover_interrupted())
        self.assertEqual(self.authority.lookup("run")[1], ApprovalState.FAILED)

    def test_immutable_evidence_and_tampering(self):
        self.setup_run()
        self.execute(message())
        with closing(sqlite3.connect(self.path)) as db:
            for sql in ("DELETE FROM events", "UPDATE events SET body='{}'",
                        "INSERT OR REPLACE INTO events SELECT * FROM events WHERE seq=1"):
                with self.assertRaises(sqlite3.IntegrityError), db:
                    db.execute(sql)
            with db:
                db.execute("UPDATE head SET digest=?", ("0" * 64,))
        with self.assertRaises(LedgerError):
            self.ledger.history()
        with self.assertRaises(LedgerError):
            self.ledger.verify_run("run", self.host._accepted)

    def test_missing_ledger_cannot_be_recreated_during_execution(self):
        self.setup_run()
        self.path.unlink()
        with self.assertRaises(LedgerError):
            self.execute(message())
        self.assertFalse(self.path.exists())
        self.http.assert_not_called()

    def test_request_only_and_replay(self):
        self.setup_run()
        with self.assertRaises(TrustedHostError):
            self.host.resolve(self.work)
        for bad in (asdict(self.work), self.receipt, replace(self.work, run_id="other")):
            with self.assertRaises(TrustedHostError):
                self.executor.execute(bad)
        with self.assertRaises(TypeError):
            self.executor.execute(self.work, model="other")
        self.http.assert_not_called()
        self.execute(message())
        with self.assertRaises(TrustedHostError):
            self.executor.execute(self.work)
        self.assertEqual(len(self.bodies), 1)

    def test_revocation_during_call_blocks_acceptance_and_retry(self):
        self.setup_run()

        def revoke():
            self.authority.revoke(self.receipt)
            return message()

        with self.assertRaises(ApprovalError):
            self.execute(revoke)
        self.assertEqual(self.ledger.history()[-1]["diagnostic"], "AUTHORIZATION_LOST")
        self.assertEqual(self.authority.lookup("run")[1], ApprovalState.REVOKED)

    def test_only_local_ledger_is_a_duplicate_source(self):
        blocked = self.root / "data" / "test" / "synthetic_runs" / "ledger.sqlite3"
        with self.assertRaises(LedgerError):
            AttemptLedger.create(blocked)
        self.assertFalse(blocked.parent.exists())
        self.setup_run()
        with patch("pathlib.Path.open", side_effect=AssertionError("unexpected corpus access")):
            self.assertEqual(self.execute(message()), MESSAGE)
