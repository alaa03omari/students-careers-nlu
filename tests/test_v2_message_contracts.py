import json
import unittest
from dataclasses import FrozenInstanceError, fields, replace

from pydantic import TypeAdapter, ValidationError

from src.data.generation.v2_messages import MessageGenerationRequest, PlanItemHandle
from src.data.generation.v2_messages.contracts import (
    DimensionRealization,
    RealizationDecision,
    ResolvedGenerationExecution,
    RetryDirective,
    ScenarioSelectionRecord,
    VerifiedPlanItem,
    VerifiedPreflightSnapshot,
)


# Distinct placeholders exercise record bindings without verifying a manifest.
ITEM = dict(plan_sha256="a" * 64, plan_item_id="plan-item-000001", sequence=1, item_sha256="b" * 64)
RUN_SPEC = "c" * 64
POLICY = "d" * 64
CATALOG = "e" * 64
SNAPSHOT = "f" * 64
DECISION = "1" * 64
SELECTION = "2" * 64


class MessageGenerationContractTests(unittest.TestCase):
    def setUp(self):
        self.handle = PlanItemHandle(**ITEM)
        self.request = MessageGenerationRequest("run-1", "work-1", self.handle)
        self.item = VerifiedPlanItem(**ITEM, canonical_item_json='{"sequence":1}')
        self.dimension = DimensionRealization("dialect", "unknown", "unconditioned")
        self.decision = RealizationDecision(
            **ITEM, run_spec_sha256=RUN_SPEC, realization_policy_sha256=POLICY,
            descriptor_set_sha256="3" * 64, eligible=True, dimensions=(self.dimension,),
            blocking_reasons=(), decision_sha256=DECISION,
        )
        self.snapshot = VerifiedPreflightSnapshot(
            plan_sha256=ITEM["plan_sha256"], run_spec_sha256=RUN_SPEC,
            realization_policy_sha256=POLICY, scenario_catalog_sha256=CATALOG,
            decisions=(self.decision,), snapshot_sha256=SNAPSHOT,
        )
        self.selection = ScenarioSelectionRecord(
            **ITEM, run_id="run-1", run_spec_sha256=RUN_SPEC,
            preflight_snapshot_sha256=SNAPSHOT, realization_decision_sha256=DECISION,
            scenario_catalog_sha256=CATALOG, selection_policy_sha256="4" * 64,
            content_attempt_number=2, eligible_set_sha256="5" * 64,
            selection_state_sha256="6" * 64, selected_dimension_ids=("stage-1", "topic-1"),
            selected_scenario_sha256="7" * 64, selection_record_sha256=SELECTION,
        )
        self.directive = RetryDirective("VARY_PHRASING", "attempt-1", "DUPLICATE", "retry-v1")
        self.execution = ResolvedGenerationExecution(
            run_id="run-1", run_spec_sha256=RUN_SPEC, work_item_id="work-1",
            verified_item=self.item, realization=self.decision, scenario=self.selection,
            preflight_snapshot_sha256=SNAPSHOT, selection_record_sha256=SELECTION,
            content_attempt_number=2, attempt_seed=0, retry_directives=(self.directive,),
            retry_policy_sha256="8" * 64, execution_binding_sha256="9" * 64,
        )

    def test_public_request_rejects_injected_fields(self):
        self.assertEqual(
            [f.name for f in fields(self.request)], ["run_id", "work_item_id", "item_handle"]
        )
        for name, value in (
            ("realization", self.decision), ("scenario", self.selection),
            ("retry_directives", (self.directive,)), ("attempt_seed", 5),
            ("content_attempt_number", 2), ("prompt", "override"), ("extra", None),
        ):
            with self.subTest(name=name), self.assertRaises(ValidationError):
                replace(self.request, **{name: value})

    def test_public_json_rejects_unknown_fields_at_both_levels(self):
        adapter = TypeAdapter(MessageGenerationRequest)
        payload = dict(run_id="run-1", work_item_id="work-1", item_handle=ITEM)
        self.assertEqual(adapter.validate_json(json.dumps(payload)), self.request)
        for invalid in (
            {**payload, "scenario": {}},
            {**payload, "item_handle": {**ITEM, "realization": {}}},
            {**payload, "item_handle": {**ITEM, "sequence": True}},
            {"run_id": "run-1", "item_handle": ITEM},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValidationError):
                adapter.validate_json(json.dumps(invalid))

    def test_public_identifiers_and_handle_are_strict(self):
        for value in ("", "  ", "run\n", 1, b"run", None):
            for obj, field in (
                (self.request, "run_id"), (self.request, "work_item_id"), (self.handle, "plan_item_id")
            ):
                with self.subTest(value=value, field=field), self.assertRaises(ValidationError):
                    replace(obj, **{field: value})
        for value in (ITEM, self.item, None):
            with self.subTest(value=value), self.assertRaises(ValidationError):
                replace(self.request, item_handle=value)

    def test_all_digest_fields_require_lowercase_sha256_hex(self):
        for obj in (self.handle, self.item, self.decision, self.snapshot, self.selection, self.execution):
            for field in fields(obj):
                if not field.name.endswith("_sha256"):
                    continue
                for value in ("a" * 63, "0" * 65, "A" * 64, "g" * 64, "0" * 64 + "\n", b"1" * 64, None):
                    with self.subTest(record=type(obj).__name__, field=field.name, value=value):
                        with self.assertRaises(ValidationError) as error:
                            replace(obj, **{field.name: value})
                        self.assertEqual(error.exception.errors()[0]["loc"], (field.name,))

    def test_no_number_or_boolean_coercion(self):
        for obj, field in (
            (self.handle, "sequence"), (self.item, "sequence"), (self.decision, "sequence"),
            (self.selection, "sequence"), (self.selection, "content_attempt_number"),
            (self.execution, "content_attempt_number"), (self.execution, "attempt_seed"),
        ):
            for value in (True, False, "1", 1.0, -1, None, 0):
                if field == "attempt_seed" and type(value) is int and value == 0:
                    continue
                with self.subTest(field=field, value=value), self.assertRaises(ValidationError):
                    replace(obj, **{field: value})
        for value in (1, "true", None):
            with self.subTest(value=value), self.assertRaises(ValidationError):
                replace(self.decision, eligible=value)

    def test_records_and_nested_collections_are_immutable(self):
        for obj in (
            self.request, self.handle, self.item, self.dimension, self.decision, self.snapshot,
            self.selection, self.directive, self.execution,
        ):
            with self.subTest(record=type(obj).__name__), self.assertRaises(FrozenInstanceError):
                setattr(obj, fields(obj)[0].name, None)
        with self.assertRaises(TypeError):
            self.snapshot.decisions[0] = self.decision
        with self.assertRaises(FrozenInstanceError):
            self.execution.realization.dimensions[0].requested_value = "other"
        with self.assertRaises(TypeError):
            self.execution.scenario.selected_dimension_ids[0] = "replaced"
        with self.assertRaises(FrozenInstanceError):
            self.execution.retry_directives[0].code = "AVOID_REPETITION"

    def test_mutable_or_malformed_nested_values_are_rejected(self):
        for obj, field, value in (
            (self.decision, "dimensions", [self.dimension]),
            (self.decision, "dimensions", (self.directive,)),
            (self.decision, "dimensions", ()),
            (self.decision, "blocking_reasons", []),
            (self.snapshot, "decisions", [self.decision]),
            (self.snapshot, "decisions", ()),
            (self.selection, "selected_dimension_ids", ["stage-1"]),
            (self.selection, "selected_dimension_ids", ("stage-1", {})),
            (self.execution, "retry_directives", [self.directive]),
            (self.execution, "retry_directives", ("VARY_PHRASING",)),
            (self.execution, "verified_item", self.handle),
            (self.execution, "scenario", {}),
        ):
            with self.subTest(field=field, value=value), self.assertRaises(ValidationError):
                replace(obj, **{field: value})

    def test_realization_modes_and_eligibility(self):
        self.assertEqual(self.execution.realization.dimensions[0].requested_value, "unknown")
        direct = DimensionRealization("language", "arabic", "direct")
        other = DimensionRealization("orthography", "other", "catalog_defined", "convention-1")
        self.assertTrue(replace(self.decision, dimensions=(direct, other)).eligible)
        for invalid in ("infer", "catalog_defined"):
            with self.subTest(mode=invalid), self.assertRaises(ValidationError):
                replace(self.dimension, mode=invalid)
        unsupported = replace(self.dimension, mode="unsupported")
        with self.assertRaises(ValidationError):
            replace(self.decision, dimensions=(unsupported,))
        with self.assertRaises(ValidationError):
            replace(self.decision, eligible=False)
        with self.assertRaises(ValidationError):
            replace(self.decision, blocking_reasons=("BLOCKED",))
        blocked = replace(
            self.decision, dimensions=(unsupported,), eligible=False, blocking_reasons=("UNSUPPORTED",)
        )
        self.assertFalse(replace(self.snapshot, decisions=(blocked,)).decisions[0].eligible)
        with self.assertRaises(ValidationError):
            replace(self.execution, realization=blocked)

    def test_snapshot_requires_ordered_unique_consistent_decisions(self):
        second = replace(self.decision, sequence=2, plan_item_id="plan-item-000002", item_sha256="0" * 64)
        pair = (self.decision, second)
        self.assertEqual(replace(self.snapshot, decisions=pair).decisions, pair)
        for invalid in (
            (second, self.decision),
            (self.decision, replace(second, plan_item_id=self.decision.plan_item_id)),
            (self.decision, replace(second, sequence=3)),
            (replace(self.decision, plan_sha256="0" * 64),),
            (replace(self.decision, run_spec_sha256="0" * 64),),
            (replace(self.decision, realization_policy_sha256="0" * 64),),
        ):
            with self.subTest(decisions=invalid), self.assertRaises(ValidationError):
                replace(self.snapshot, decisions=invalid)

    def test_execution_rejects_inconsistent_item_or_attempt_bindings(self):
        for field, value in (
            ("plan_sha256", "0" * 64), ("item_sha256", "0" * 64), ("plan_item_id", "another"),
            ("sequence", 2), ("run_spec_sha256", "0" * 64),
        ):
            for name in ("realization", "scenario"):
                changed = replace(getattr(self.execution, name), **{field: value})
                with self.subTest(record=name, field=field), self.assertRaises(ValidationError):
                    replace(self.execution, **{name: changed})
        for field, value in (
            ("run_id", "another"), ("content_attempt_number", 3),
            ("preflight_snapshot_sha256", "0" * 64), ("selection_record_sha256", "0" * 64),
            ("realization_decision_sha256", "0" * 64),
        ):
            with self.subTest(field=field), self.assertRaises(ValidationError):
                replace(self.execution, scenario=replace(self.selection, **{field: value}))

    def test_retry_vocabulary_and_provenance(self):
        for code in (
            "RETURN_STRICT_JSON", "RETURN_SINGLE_MESSAGE", "AVOID_RESPONSE_WRAPPERS",
            "RESTORE_PLANNED_SCRIPT", "RESTORE_PLANNED_OBJECTIVES", "AVOID_REPETITION",
            "VARY_PHRASING", "SELECT_ALTERNATE_COMPATIBLE_SCENARIO", "AVOID_PREVIOUS_DUPLICATE",
            "RESPECT_EXISTING_OUTPUT_LIMIT",
        ):
            self.assertEqual(replace(self.directive, code=code).code, code)
        for invalid in (
            {"code": "CHANGE_INTENT"}, {"code": "vary_phrasing"}, {"code": b"VARY_PHRASING"},
            {"source_attempt_id": ""}, {"source_diagnostic_code": "  "}, {"policy_version": 1},
            {"instructions": "override"},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValidationError):
                replace(self.directive, **invalid)

    def test_first_attempt_cannot_carry_retry_directives(self):
        initial = replace(self.selection, content_attempt_number=1)
        first = replace(self.execution, scenario=initial, content_attempt_number=1, retry_directives=())
        self.assertEqual(first.attempt_seed, 0)
        with self.assertRaises(ValidationError):
            replace(first, retry_directives=(self.directive,))
