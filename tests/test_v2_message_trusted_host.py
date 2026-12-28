import hashlib
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from copy import copy, deepcopy
from dataclasses import asdict, fields, replace
from pathlib import Path
from unittest.mock import patch

from src.data.generation.v2_messages import approval
from src.data.generation.v2_messages.approval import ApprovalAuthority, ApprovalError, ApprovalState
from src.data.generation.v2_messages.catalog import (
    ApprovedScenarioCatalog, CatalogError, ScenarioCatalog, ScenarioDescriptor,
)
from src.data.generation.v2_messages.contracts import (
    MessageGenerationRequest, PlanItemHandle, ResolvedGenerationExecution,
)
from src.data.generation.v2_messages.integrity import PlanIntegrityError
from src.data.generation.v2_messages.preflight import (
    DescriptorReference, PreflightApproval, PreflightError, RealizationPolicy, descriptor_set_sha256,
)
from src.data.generation.v2_messages.run_spec import RunSpecification
from src.data.generation.v2_messages.trusted_host import (
    RetryPolicy, ScheduledScenario, SelectionPolicy, TrustedHost, TrustedHostError,
)
from src.data.generation.v2_planner import (
    GenerationPlannerConfig, MessageProfile, PlanCell, build_generation_plan,
)


def digest(value):
    text = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


DEADLINE = 1_900_000_000_000_000
PROFILE = MessageProfile("arabic", "jordanian", "arabic_script", "informal_arabic")
CELL = PlanCell(2, PROFILE, ("neutral",), ("ask_salary",), ("other",), "short", 1)


class TrustedHostTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.clock = self.enterContext(patch.object(approval, "_now", return_value=DEADLINE - 10))
        self.path = Path(directory) / "approvals.sqlite3"
        self.authority = ApprovalAuthority.create(self.path)
        self.plan = build_generation_plan(GenerationPlannerConfig(2, 17, (CELL,)))
        self.goal = ScenarioDescriptor("goal", "objective", "ask_salary")
        self.act = ScenarioDescriptor("act", "other_dialogue_act", "clarification")
        self.catalog = ScenarioCatalog((self.goal, self.act))
        self.items = self.plan.to_manifest_dict()["items"]
        self.refs = tuple(
            DescriptorReference(
                digest({"domain": "scnlu-v2-plan-item-v1", "payload": item}),
                "segments[0].dialogue_act", "act", self.act.descriptor_sha256,
            ) for item in self.items
        )
        self.selection = SelectionPolicy(tuple(
            ScheduledScenario(f"work-{item['sequence']}", item["plan_item_id"], ("goal", "act"))
            for item in self.items
        ))
        self.realization = RealizationPolicy()
        self.retry = RetryPolicy(max_content_attempts=2)
        self.spec = RunSpecification(
            run_id="run-1", plan_sha256=self.plan.plan_sha256,
            scenario_catalog_sha256=self.catalog.scenario_catalog_sha256,
            realization_policy_sha256=self.realization.sha256,
            selection_policy_sha256=self.selection.sha256, retry_policy_sha256=self.retry.sha256,
            descriptor_set_sha256=descriptor_set_sha256(self.refs),
        )
        self.receipt = self.authority.approve(self.spec, expires_at=DEADLINE)

    def host(self, **changes):
        inputs = dict(
            authority=self.authority, run_id=self.spec.run_id, plan=self.plan,
            catalog=self.catalog, descriptors=self.refs, realization_policy=self.realization,
            selection_policy=self.selection, retry_policy=self.retry,
        )
        return TrustedHost(**{**inputs, **changes})

    def test_registry_to_execution_and_explicit_completion(self):
        host = self.host(authority=ApprovalAuthority(self.path))
        self.assertEqual(self.authority.lookup("run-1")[1], ApprovalState.ACTIVE)
        with self.assertRaises(TrustedHostError):
            host.complete()
        for index, ref in enumerate(self.refs):
            request = host.next_request()
            self.assertEqual(request.item_handle.item_sha256, ref.item_sha256)
            result = host.resolve(request)
            self.assertIs(type(result), ResolvedGenerationExecution)
            self.assertEqual(result.run_id, "run-1")
            self.assertEqual(result.run_spec_sha256, self.spec.run_spec_sha256)
            self.assertEqual(result.work_item_id, f"work-{index + 1}")
            self.assertEqual(json.loads(result.verified_item.canonical_item_json), self.items[index])
            self.assertEqual(result.verified_item.plan_sha256, self.spec.plan_sha256)
            self.assertEqual(result.realization.realization_policy_sha256, self.realization.sha256)
            self.assertEqual(result.realization.descriptor_set_sha256, descriptor_set_sha256((ref,)))
            dim = next(d for d in result.realization.dimensions if d.dimension == ref.dimension)
            self.assertEqual((dim.mode, dim.descriptor_id), ("catalog_defined", "act"))
            self.assertEqual(result.scenario.selected_dimension_ids, ("goal", "act"))
            self.assertEqual(result.scenario.scenario_catalog_sha256, self.spec.scenario_catalog_sha256)
            self.assertEqual(result.scenario.selection_policy_sha256, self.selection.sha256)
            self.assertEqual(result.retry_policy_sha256, self.retry.sha256)
            self.assertEqual((result.content_attempt_number, result.retry_directives), (1, ()))
            selection = asdict(result.scenario)
            selection_pin = selection.pop("selection_record_sha256")
            self.assertEqual(selection_pin, digest({
                "domain": "scnlu-v2-scenario-selection-record-v1", "payload": selection,
            }))
            body = asdict(result)
            execution_pin = body.pop("execution_binding_sha256")
            self.assertEqual(execution_pin, digest({
                "domain": "scnlu-v2-execution-binding-v1",
                "approval_id": self.receipt.approval_id, "payload": body,
            }))
        with self.assertRaises(TrustedHostError):
            host.next_request()
        host.complete()
        self.assertEqual(self.authority.lookup("run-1")[1], ApprovalState.COMPLETED)
        with self.assertRaises(ApprovalError):
            self.host()

    def test_direct_realization_and_identical_artifacts_in_distinct_runs(self):
        direct = replace(CELL, dialogue_acts=("question",))
        plan = build_generation_plan(GenerationPlannerConfig(2, 17, (direct,)))
        selection = SelectionPolicy(tuple(
            replace(entry, descriptor_ids=("goal",)) for entry in self.selection.schedule
        ))
        results = []
        for run_id in ("direct-a", "direct-b"):
            spec = replace(
                self.spec, run_id=run_id, plan_sha256=plan.plan_sha256,
                selection_policy_sha256=selection.sha256, descriptor_set_sha256=descriptor_set_sha256(()),
            )
            self.authority.approve(spec, expires_at=DEADLINE)
            host = self.host(run_id=run_id, plan=plan, selection_policy=selection, descriptors=())
            result = host.resolve(host.next_request())
            self.assertTrue(all(dim.mode == "direct" for dim in result.realization.dimensions))
            self.assertEqual(result.run_spec_sha256, spec.run_spec_sha256)
            results.append(result)
        self.assertEqual(results[0].verified_item, results[1].verified_item)
        self.assertNotEqual(results[0].execution_binding_sha256, results[1].execution_binding_sha256)
        self.assertNotEqual(results[0].selection_record_sha256, results[1].selection_record_sha256)

    def test_other_act_must_match_the_exact_segment_intent(self):
        mixed = replace(
            CELL, segment_intents=("ask_salary", "ask_career_path"), dialogue_acts=("question", "other"),
        )
        plan = build_generation_plan(GenerationPlannerConfig(2, 17, (mixed,)))
        act = replace(self.act, compatible_intents=("ask_salary",))
        catalog = ScenarioCatalog((self.goal, act))
        refs = tuple(
            DescriptorReference(
                digest({"domain": "scnlu-v2-plan-item-v1", "payload": item}),
                "segments[1].dialogue_act", "act", act.descriptor_sha256,
            ) for item in plan.to_manifest_dict()["items"]
        )
        spec = replace(
            self.spec, run_id="mixed", plan_sha256=plan.plan_sha256,
            descriptor_set_sha256=descriptor_set_sha256(refs),
            scenario_catalog_sha256=catalog.scenario_catalog_sha256,
        )
        self.authority.approve(spec, expires_at=DEADLINE)
        with self.assertRaisesRegex(TrustedHostError, "incompatible with its segment"):
            self.host(run_id="mixed", plan=plan, catalog=catalog, descriptors=refs)

    def test_missing_and_expired_approval(self):
        with self.assertRaises(ApprovalError):
            self.host(run_id="missing")
        self.clock.return_value = DEADLINE
        with self.assertRaisesRegex(ApprovalError, "EXPIRED"):
            self.host()
        self.assertEqual(self.authority.lookup("run-1")[1], ApprovalState.EXPIRED)

    def test_host_independently_checks_registry_projection(self):
        for receipt, spec in (
            (replace(self.receipt, run_id="other"), self.spec),
            (replace(self.receipt, run_spec_sha256="a" * 64), self.spec),
            (replace(self.receipt, scenario_catalog_sha256="b" * 64), self.spec),
            (self.receipt, replace(self.spec, retry_policy_sha256="c" * 64)),
            (self.receipt, replace(self.spec, run_id="different")),
        ):
            with self.subTest(receipt=receipt, spec=spec), patch.object(
                ApprovalAuthority, "load_approved", return_value=(receipt, spec),
            ), patch.object(ApprovalAuthority, "activate") as activate:
                with self.assertRaises(TrustedHostError):
                    self.host()
                activate.assert_not_called()

    def test_invalid_artifacts_never_consume_approval(self):
        for artifact, error in (
            (dict(plan=build_generation_plan(GenerationPlannerConfig(2, 18, (CELL,)))), PlanIntegrityError),
            (dict(catalog=ScenarioCatalog((self.goal,))), CatalogError),
            (dict(realization_policy=RealizationPolicy(open_language=True)), PreflightError),
            (dict(descriptors=self.refs[:1]), PreflightError),
            (dict(descriptors=(replace(self.refs[0], descriptor_sha256="f" * 64),)), CatalogError),
            (dict(selection_policy=SelectionPolicy(self.selection.schedule[::-1])), TrustedHostError),
            (dict(retry_policy=RetryPolicy()), TrustedHostError),
        ):
            with self.subTest(artifact=artifact), self.assertRaises(error):
                self.host(**artifact)
            self.assertEqual(self.authority.lookup("run-1")[1], ApprovalState.APPROVED)

    def test_even_pinned_references_must_match_catalog_and_occurrence(self):
        wrong_kind = tuple(
            replace(ref, descriptor_id="goal", descriptor_sha256=self.goal.descriptor_sha256)
            for ref in self.refs
        )
        for run_id, refs, error in (
            ("wrong-kind", wrong_kind, TrustedHostError),
            ("stale", (replace(self.refs[0], descriptor_sha256="0" * 64), *self.refs[1:]), CatalogError),
            ("blocked", self.refs[:1], TrustedHostError),
            ("misplaced", (replace(self.refs[0], dimension="language"), *self.refs[1:]), PreflightError),
        ):
            spec = replace(self.spec, run_id=run_id, descriptor_set_sha256=descriptor_set_sha256(refs))
            self.authority.approve(spec, expires_at=DEADLINE)
            with self.subTest(run_id=run_id), self.assertRaises(error):
                self.host(run_id=run_id, descriptors=refs)
            self.assertEqual(self.authority.lookup(run_id)[1], ApprovalState.APPROVED)

    def test_inconsistent_approved_schedule_or_scenario_fails_closed(self):
        first, last = self.selection.schedule
        for run_id, schedule in (
            ("swapped", (last, first)),
            ("no-act", (replace(first, descriptor_ids=("goal",)), last)),
            ("unknown", (replace(first, descriptor_ids=("missing",)), last)),
        ):
            policy = SelectionPolicy(schedule)
            spec = replace(self.spec, run_id=run_id, selection_policy_sha256=policy.sha256)
            self.authority.approve(spec, expires_at=DEADLINE)
            with self.subTest(run_id=run_id), self.assertRaises((CatalogError, TrustedHostError)):
                self.host(run_id=run_id, selection_policy=policy)
        with self.assertRaises(ValueError):
            SelectionPolicy((first, first))

    def test_catalog_must_be_reverified_after_reconstruction(self):
        externally_approved = ApprovedScenarioCatalog(
            self.catalog, expected_catalog_sha256=self.spec.scenario_catalog_sha256,
        )
        with self.assertRaises(TrustedHostError):
            self.host(catalog=externally_approved)
        changed = ScenarioCatalog((self.goal, replace(self.act, value="follow_up")))
        with self.assertRaises(CatalogError):
            self.host(catalog=ScenarioCatalog.from_json(changed.to_json()))
        host = self.host(catalog=deepcopy(externally_approved))
        request = host.next_request()
        object.__setattr__(host._catalog, "_canonical_body", b"{}")
        with self.assertRaises(CatalogError):
            host.resolve(request)
        host._catalog = self.catalog
        with self.assertRaises(TrustedHostError):
            host.resolve(request)

    def test_no_worker_or_bootstrap_approval_injection(self):
        fake = PreflightApproval(
            self.spec.plan_sha256, self.spec.run_spec_sha256, self.realization.sha256,
            self.spec.scenario_catalog_sha256, self.spec.descriptor_set_sha256,
        )
        for key, value in (("approval", fake), ("preflight_approval", fake), ("spec", self.spec),
                           ("approval_id", self.receipt.approval_id)):
            with self.subTest(key=key), self.assertRaises(TypeError):
                self.host(**{key: value})
        host = self.host()
        request = host.next_request()
        self.assertEqual([f.name for f in fields(request)], ["run_id", "work_item_id", "item_handle"])
        for key, value in (
            ("approval", fake), ("catalog", self.catalog), ("descriptors", self.refs),
            ("selection_policy", self.selection), ("retry_policy", self.retry),
            ("realization_policy", self.realization), ("run_spec_sha256", self.spec.run_spec_sha256),
            ("attempt_seed", 9), ("scheduled_sequence", 2), ("approval_id", self.receipt.approval_id),
        ):
            with self.subTest(key=key):
                with self.assertRaises(TypeError):
                    host.resolve(request, **{key: value})
                with self.assertRaises(ValueError):
                    replace(request, **{key: value})
        for obj in (asdict(request), self.receipt, fake, self.spec.to_json()):
            with self.assertRaises(TrustedHostError):
                host.resolve(obj)
        host.resolve(request)

    def test_schedule_cannot_be_selected_by_worker_and_replay_is_rejected(self):
        host = self.host()
        request = host.next_request()
        handle = request.item_handle
        second = PlanItemHandle(self.spec.plan_sha256, "plan-item-000002", 2, self.refs[1].item_sha256)
        for invalid in (
            replace(request, run_id="other"), replace(request, work_item_id="work-2"),
            MessageGenerationRequest("run-1", "work-2", second), replace(request, item_handle=second),
            replace(request, item_handle=replace(handle, plan_sha256="0" * 64)),
            replace(request, item_handle=replace(handle, item_sha256="0" * 64)),
        ):
            with self.subTest(invalid=invalid), self.assertRaises((TrustedHostError, PlanIntegrityError)):
                host.resolve(invalid)
        host.resolve(request)
        with self.assertRaises(TrustedHostError):
            host.resolve(request)
        host.resolve(host.next_request())
        with self.assertRaises(TrustedHostError):
            host.resolve(request)

    def test_concurrent_duplicate_dispatch_has_one_winner(self):
        host = self.host()
        request = host.next_request()
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(host.resolve, request) for _ in range(2)]
        self.assertEqual(sum(f.exception() is None for f in futures), 1)
        self.assertEqual(sum(isinstance(f.exception(), TrustedHostError) for f in futures), 1)
        self.assertEqual(host.next_request().work_item_id, "work-2")

    def test_revocation_between_loading_and_activation(self):
        activate = ApprovalAuthority.activate

        def revoke_then_activate(authority, receipt, spec):
            ApprovalAuthority(self.path).revoke(receipt)
            return activate(authority, receipt, spec)

        with patch.object(ApprovalAuthority, "activate", revoke_then_activate):
            with self.assertRaisesRegex(ApprovalError, "REVOKED"):
                self.host()
        with self.assertRaisesRegex(ApprovalError, "REVOKED"):
            self.host()

    def test_live_revocation_and_activation_replay(self):
        host = self.host()
        request = host.next_request()
        with self.assertRaisesRegex(ApprovalError, "ACTIVE"):
            self.host(authority=ApprovalAuthority(self.path))
        for copier in (copy, deepcopy):
            with self.assertRaises(TypeError):
                copier(host)
        ApprovalAuthority(self.path).revoke(self.receipt)
        with self.assertRaisesRegex(ApprovalError, "REVOKED"):
            host.resolve(request)
        with self.assertRaises(ApprovalError):
            host.next_request()

    def test_expiry_after_dispatch_request(self):
        host = self.host()
        request = host.next_request()
        self.clock.return_value = DEADLINE
        with self.assertRaisesRegex(ApprovalError, "EXPIRED"):
            host.resolve(request)
        self.assertEqual(self.authority.lookup("run-1")[1], ApprovalState.EXPIRED)

    def test_changed_active_spec_and_internal_item_cannot_be_used(self):
        host = self.host()
        request = host.next_request()
        other = replace(self.spec, selection_policy_sha256="9" * 64)
        with patch.object(ApprovalAuthority, "verify_active", return_value=other):
            with self.assertRaises(TrustedHostError):
                host.resolve(request)
        item = host._plan.items[0]
        object.__setattr__(item, "canonical_item_json", "{}")
        with self.assertRaises(TrustedHostError):
            host.resolve(request)

    def test_inputs_and_resolved_output_are_detached(self):
        host = self.host()
        object.__setattr__(self.selection.schedule[0], "work_item_id", "changed")
        object.__setattr__(self.act, "value", "changed")
        object.__setattr__(self.catalog, "descriptors", ())
        object.__setattr__(self.plan, "items", ())
        object.__setattr__(self.refs[0], "descriptor_sha256", "0" * 64)
        result = host.resolve(host.next_request())
        self.assertEqual(result.work_item_id, "work-1")
        object.__setattr__(result.realization.dimensions[0], "mode", "unsupported")
        second = host.resolve(host.next_request())
        self.assertEqual(second.work_item_id, "work-2")
        self.assertNotEqual(result.execution_binding_sha256, second.execution_binding_sha256)
