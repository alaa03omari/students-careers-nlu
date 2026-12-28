import hashlib
import json
import unittest
from dataclasses import FrozenInstanceError, asdict, replace

from pydantic import TypeAdapter, ValidationError

from src.data.generation.v2_messages.contracts import ApprovedPlanReference, VerifiedPreflightSnapshot
from src.data.generation.v2_messages.integrity import PlanIntegrityError, VerifiedPlanSnapshot
from src.data.generation.v2_messages.preflight import (
    DescriptorReference, PreflightApproval, PreflightError, PreflightResolver,
    RealizationPolicy, descriptor_set_sha256,
)
from src.data.generation.v2_planner import (
    GenerationPlannerConfig, MessageProfile, PlanCell, build_generation_plan,
)


PROFILE = MessageProfile("arabic", "jordanian", "arabic_script", "informal_arabic")
CELL = PlanCell(1, PROFILE, ("neutral",), ("ask_salary",), ("question",), "short", 1)
OPTIONAL = ("dialect", "script_style", "orthography", "emotion", "dialogue_act")
OPEN = RealizationPolicy(open_language=True, unconditioned_unknowns=OPTIONAL)
PATHS = ("language", "dialect", "script_style", "orthography", "emotion_labels[0]",
         "segments[0].dialogue_act")


def all_labels(label):
    return replace(CELL, profile=MessageProfile(*([label] * 4)),
                   emotion_labels=(label,), dialogue_acts=(label,))


def verified(*cells, seed=12):
    plan = build_generation_plan(GenerationPlannerConfig(sum(c.count for c in cells), seed, cells))
    return pin(plan)


def pin(plan):
    export = plan.to_manifest_dict()
    approval = ApprovedPlanReference(
        export["plan_sha256"], export["manifest_version"], export["planner_algorithm_version"],
        export["target_count"], "offline-baseline",
    )
    return VerifiedPlanSnapshot(plan, approval=approval)


def approve(plan, policy, refs=()):
    return PreflightApproval(
        plan.plan_sha256, "1" * 64, policy.sha256, "2" * 64, descriptor_set_sha256(refs),
    )


def build(plan, policy=RealizationPolicy(), refs=()):
    return PreflightResolver(plan, approval=approve(plan, policy, refs), policy=policy, descriptors=refs)


def scheduled(resolver, plan, sequence=1):
    return resolver.resolve(
        plan.handle_for(sequence), scheduled_item_id=f"plan-item-{sequence:06d}",
        scheduled_sequence=sequence,
    )


def dimensions(decision):
    return {dim.dimension: dim for dim in decision.dimensions}


def digest(domain, record, omitted):
    payload = asdict(record)
    del payload[omitted]
    data = json.dumps({"domain": domain, "payload": payload}, ensure_ascii=False,
                      sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


class RealizationTests(unittest.TestCase):
    def test_modified_verified_content_cannot_make_an_unknown_item_eligible(self):
        plan = verified(all_labels("unknown"))
        policy = RealizationPolicy()
        approval = approve(plan, policy)
        self.assertEqual(build(plan, policy).blocked_item_ids, ("plan-item-000001",))
        item = plan.items[0]
        original = item.canonical_item_json
        substitute = verified(CELL).items[0]
        for content in (substitute.canonical_item_json, original + "\n", "{"):
            with self.subTest(content=content[:30]):
                object.__setattr__(item, "canonical_item_json", content)
                with self.assertRaisesRegex(PreflightError, "PLAN_ITEM_CONTENT_MISMATCH"):
                    PreflightResolver(plan, approval=approval, policy=policy)
        # Replacing the cached digest along with the content cannot override the approved plan.
        object.__setattr__(item, "canonical_item_json", substitute.canonical_item_json)
        object.__setattr__(item, "item_sha256", substitute.item_sha256)
        with self.assertRaisesRegex(PreflightError, "PLAN_ITEM_CONTENT_MISMATCH"):
            PreflightResolver(plan, approval=approval, policy=policy)
        object.__setattr__(item, "canonical_item_json", original)
        with self.assertRaisesRegex(PreflightError, "PLAN_ITEM_CONTENT_MISMATCH"):
            PreflightResolver(plan, approval=approval, policy=policy)

    def test_known_targets_are_direct_and_preserve_segments_emotions_and_budgets(self):
        cell = PlanCell(
            1, PROFILE, ("anxiety", "excitement"), ("no_task", "compare_paths"),
            ("greeting", "request"), "long", 4, 3, segment_is_social=(True, False),
        )
        plan = verified(cell)
        decision = scheduled(build(plan, OPEN), plan)
        self.assertTrue(all(d.mode == "direct" for d in decision.dimensions))
        self.assertEqual([(d.dimension, d.requested_value) for d in decision.dimensions], [
            ("language", "arabic"), ("dialect", "jordanian"), ("script_style", "arabic_script"),
            ("orthography", "informal_arabic"), ("emotion_labels[0]", "anxiety"),
            ("emotion_labels[1]", "excitement"), ("segments[0].intent", "no_task"),
            ("segments[0].dialogue_act", "greeting"), ("segments[0].is_social", "true"),
            ("segments[1].intent", "compare_paths"), ("segments[1].dialogue_act", "request"),
            ("segments[1].is_social", "false"), ("length_class", "long"),
            ("social_mode", "mixed_social_task"), ("slot_target_count", "4"),
            ("comparison_participant_count", "3"),
        ])

    def test_unknown_permissions_are_independent_and_closed_by_default(self):
        plan = verified(all_labels("unknown"))
        for permission in (None, "language", *OPTIONAL):
            with self.subTest(permission=permission):
                policy = RealizationPolicy(
                    open_language=permission == "language",
                    unconditioned_unknowns=(permission,) if permission in OPTIONAL else (),
                )
                resolver = build(plan, policy)
                decision = resolver.snapshot.decisions[0]
                self.assertFalse(decision.eligible)
                for kind, path in zip(("language", *OPTIONAL), PATHS):
                    dim = dimensions(decision)[path]
                    self.assertEqual(dim.requested_value, "unknown")
                    expected = "unconditioned" if permission == kind else "unsupported"
                    self.assertEqual(dim.mode, expected)
                    if expected == "unsupported":
                        self.assertIn(f"{path}:UNKNOWN_NOT_AUTHORIZED", decision.blocking_reasons)
                with self.assertRaisesRegex(PreflightError, "RUN_BLOCKED"):
                    scheduled(resolver, plan)
        decision = scheduled(build(plan, OPEN), plan)
        self.assertEqual([d.dimension for d in decision.dimensions if d.mode == "unconditioned"],
                         list(PATHS))

    def test_exact_unknown_outcome_cannot_be_authorized(self):
        plan = verified(all_labels("unknown"))
        for kind, path in zip(("language", *OPTIONAL), PATHS):
            with self.subTest(kind=kind):
                resolver = build(plan, replace(OPEN, exact_unknowns=(kind,)))
                decision = resolver.snapshot.decisions[0]
                self.assertEqual(decision.blocking_reasons, (f"{path}:EXACT_UNKNOWN_UNSUPPORTED",))
                self.assertEqual(dimensions(decision)[path].mode, "unsupported")
                with self.assertRaises(PreflightError):
                    scheduled(resolver, plan)

    def test_open_language_accounting_and_partial_evidence(self):
        profile = MessageProfile("unknown", "not_applicable", "latin_script", "standard_english")
        plan = verified(replace(CELL, profile=profile, count=2), CELL)
        closed = build(plan, RealizationPolicy(unconditioned_unknowns=OPTIONAL))
        self.assertEqual(closed.open_language_item_ids, ())
        self.assertEqual(len(closed.blocked_item_ids), 2)
        resolver = build(plan, RealizationPolicy(open_language=True))
        self.assertEqual(resolver.open_language_item_ids, closed.blocked_item_ids)
        self.assertEqual(resolver.open_language_count, 2)
        self.assertEqual(closed.open_language_count, 0)
        for item in plan.items:
            dims = dimensions(scheduled(resolver, plan, item.sequence))
            if item.plan_item_id in resolver.open_language_item_ids:
                self.assertEqual(dims["language"].mode, "unconditioned")
                self.assertEqual(dims["language"].requested_value, "unknown")
                for field in ("dialect", "script_style", "orthography"):
                    self.assertEqual(dims[field].mode, "direct")
                    self.assertEqual(dims[field].requested_value, getattr(profile, field))
            else:
                self.assertTrue(all(d.mode == "direct" for d in dims.values()))
                with self.assertRaisesRegex(PreflightError, "RUN_BLOCKED"):
                    scheduled(closed, plan, item.sequence)

    def test_no_msa_neutral_or_other_substitution(self):
        cell = replace(CELL, profile=MessageProfile("arabic", "unknown", "latin_script", "arabizi"),
                       emotion_labels=("unknown",))
        plan = verified(cell)
        dims = dimensions(scheduled(build(plan, OPEN), plan))
        self.assertEqual(dims["orthography"].requested_value, "arabizi")
        self.assertEqual(dims["language"].requested_value, "arabic")
        for path in ("dialect", "emotion_labels[0]"):
            self.assertEqual((dims[path].requested_value, dims[path].mode), ("unknown", "unconditioned"))

    def test_other_requires_one_approved_descriptor_per_occurrence(self):
        plan = verified(all_labels("other"))
        item = plan.items[0]
        refs = tuple(DescriptorReference(item.item_sha256, path, f"ref-{i}", str(i) * 64)
                     for i, path in enumerate(PATHS))
        for i, path in enumerate(PATHS):
            with self.subTest(path=path):
                blocked = build(plan, OPEN, refs[:i] + refs[i + 1:])
                decision = blocked.snapshot.decisions[0]
                self.assertEqual(decision.blocking_reasons, (f"{path}:MISSING_APPROVED_DESCRIPTOR",))
                self.assertEqual(dimensions(decision)[path].mode, "unsupported")
                with self.assertRaises(PreflightError):
                    scheduled(blocked, plan)
        resolver = build(plan, OPEN, refs)
        decision = scheduled(resolver, plan)
        self.assertEqual(decision.descriptor_set_sha256, descriptor_set_sha256(refs))
        self.assertEqual(build(plan, OPEN, refs[::-1]).snapshot, resolver.snapshot)
        for ref in refs:
            dim = dimensions(decision)[ref.dimension]
            self.assertEqual((dim.mode, dim.requested_value, dim.descriptor_id),
                             ("catalog_defined", "other", ref.descriptor_id))

    def test_descriptors_cannot_override_or_cross_items_and_segments(self):
        cell = replace(CELL, count=2, segment_intents=("ask_salary", "ask_salary"),
                       dialogue_acts=("other", "other"))
        plan = verified(cell)
        first = DescriptorReference(plan.items[0].item_sha256, PATHS[-1], "act", "a" * 64)
        second = replace(first, dimension="segments[1].dialogue_act")
        one = build(plan, OPEN, (first, second))
        self.assertEqual(one.blocked_item_ids, (plan.items[1].plan_item_id,))
        self.assertEqual(len(one.snapshot.decisions[1].blocking_reasons), 2)
        for refs in (
            (first, first), (first, replace(second, descriptor_sha256="f" * 64)),
            (replace(first, item_sha256="f" * 64),), (replace(first, dimension="language"),),
            (replace(first, dimension="segments[2].dialogue_act"),),
        ):
            with self.subTest(refs=refs), self.assertRaises(PreflightError):
                build(plan, OPEN, refs)
        approval = approve(plan, OPEN, (first,))
        changed = replace(first, descriptor_sha256="b" * 64)
        for refs in ((), (second,), (changed,), [first]):
            with self.subTest(refs=refs), self.assertRaises(PreflightError):
                PreflightResolver(plan, approval=approval, policy=OPEN, descriptors=refs)
        updated = (changed, replace(second, descriptor_sha256=changed.descriptor_sha256))
        changed_snapshot = build(plan, OPEN, updated).snapshot
        self.assertNotEqual(changed_snapshot.decisions[0].decision_sha256,
                            one.snapshot.decisions[0].decision_sha256)
        self.assertEqual(changed_snapshot.decisions[1], one.snapshot.decisions[1])
        with self.assertRaises(PreflightError):
            one.verify_snapshot(changed_snapshot)

    def test_strict_policy_and_approval(self):
        for kwargs in (
            dict(open_language=1), dict(unconditioned_unknowns=("language",)),
            dict(unconditioned_unknowns=["emotion"]), dict(unconditioned_unknowns=("intent",)),
            dict(exact_unknowns=("emotion", "emotion")), dict(unconditioned_unknowns=("other",)),
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValidationError):
                RealizationPolicy(**kwargs)
        self.assertEqual(OPEN.sha256, replace(OPEN, unconditioned_unknowns=OPTIONAL[::-1]).sha256)
        plan = verified(CELL)
        approval = approve(plan, OPEN)
        with self.assertRaises(ValidationError):
            replace(approval, run_spec_sha256="invalid")
        for bad in (None, replace(approval, plan_sha256="f" * 64), approve(plan, RealizationPolicy())):
            with self.assertRaises(PreflightError):
                PreflightResolver(plan, approval=bad, policy=OPEN)
        with self.assertRaises(PreflightError):
            PreflightResolver(plan.items[0], approval=approval, policy=OPEN)

    def test_contradictory_pinned_requirements_are_rejected(self):
        plan = build_generation_plan(GenerationPlannerConfig(1, 0, (CELL,)))
        item = plan.items[0]
        for change in (
            dict(profile=replace(PROFILE, language="english")),
            dict(emotion_labels=("unknown", "neutral")), dict(emotion_labels=("anxiety", "anxiety")),
            dict(segments=(replace(item.segments[0], dialogue_act="greeting"),)),
            dict(comparison_participant_count=1), dict(social_mode="context_only"),
            dict(length_class="long"),
        ):
            with self.subTest(change=change):
                contradictory = pin(replace(plan, items=(replace(item, **change),)))
                with self.assertRaisesRegex(PreflightError, "CONTRADICTORY"):
                    build(contradictory, OPEN)


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        self.plan = verified(replace(CELL, count=2), all_labels("unknown"))
        self.resolver = build(self.plan, OPEN)
        self.snapshot = self.resolver.snapshot

    def test_exact_coverage_immutable_round_trip_and_independent_digests(self):
        snapshot = self.snapshot
        self.assertEqual(len(snapshot.decisions), self.plan.target_count)
        self.assertEqual(build(self.plan, OPEN).snapshot, snapshot)
        for item, decision in zip(self.plan.items, snapshot.decisions):
            self.assertEqual(decision.run_spec_sha256, "1" * 64)
            self.assertEqual(decision.realization_policy_sha256, OPEN.sha256)
            for name in ("plan_item_id", "sequence", "item_sha256", "plan_sha256"):
                self.assertEqual(getattr(decision, name), getattr(item, name))
            self.assertIs(scheduled(self.resolver, self.plan, item.sequence), decision)
            self.assertEqual(decision.decision_sha256,
                             digest("scnlu-v2-realization-decision-v1", decision, "decision_sha256"))
        self.assertEqual(snapshot.snapshot_sha256,
                         digest("scnlu-v2-preflight-snapshot-v1", snapshot, "snapshot_sha256"))
        adapter = TypeAdapter(VerifiedPreflightSnapshot)
        restored = adapter.validate_json(adapter.dump_json(snapshot))
        self.assertIs(self.resolver.verify_snapshot(restored), snapshot)
        with self.assertRaises(FrozenInstanceError):
            snapshot.decisions[0].dimensions[0].mode = "unsupported"
        with self.assertRaises(TypeError):
            snapshot.decisions[0] = snapshot.decisions[1]
        with self.assertRaises(FrozenInstanceError):
            self.resolver.snapshot = restored

    def test_missing_duplicate_swapped_foreign_and_modified_decisions(self):
        a, b, c = self.snapshot.decisions
        altered = replace(a.dimensions[0], requested_value="mixed")
        for decisions in (
            (a, b), (a, a, c), (b, a, c), (replace(a, plan_item_id="foreign"), b, c),
            (replace(a, item_sha256=b.item_sha256), b, c),
            (replace(a, decision_sha256=b.decision_sha256), b, c),
            (replace(a, descriptor_set_sha256="d" * 64), b, c),
            (replace(a, dimensions=(altered, *a.dimensions[1:])), b, c),
            (replace(a, dimensions=b.dimensions, item_sha256=b.item_sha256), b, c),
        ):
            with self.subTest(ids=[d.plan_item_id for d in decisions]):
                with self.assertRaises(ValueError):
                    self.resolver.verify_snapshot(replace(self.snapshot, decisions=decisions))

    def test_corrupted_stored_snapshot_rejected_even_with_a_valid_copy(self):
        valid = replace(self.snapshot)
        object.__setattr__(self.snapshot, "scenario_catalog_sha256", "9" * 64)
        with self.assertRaisesRegex(PreflightError, "PREFLIGHT_DIGEST_MISMATCH"):
            scheduled(self.resolver, self.plan)
        with self.assertRaisesRegex(PreflightError, "PREFLIGHT_DIGEST_MISMATCH"):
            self.resolver.verify_snapshot(valid)
        updated = digest("scnlu-v2-preflight-snapshot-v1", self.snapshot, "snapshot_sha256")
        object.__setattr__(self.snapshot, "snapshot_sha256", updated)
        with self.assertRaises(PreflightError):
            scheduled(self.resolver, self.plan)
        with self.assertRaises(PreflightError):
            self.resolver.verify_snapshot(valid)

    def test_resolution_rejects_corruption_in_an_unscheduled_decision(self):
        decision = self.snapshot.decisions[-1]
        object.__setattr__(decision, "dimensions", decision.dimensions[:-1])
        with self.assertRaises(PreflightError):
            scheduled(self.resolver, self.plan, 1)

    def test_resolution_rechecks_the_selected_decision_after_preflight(self):
        # Simulate storage corruption bypassing normal frozen field assignment.
        decision = self.snapshot.decisions[0]
        object.__setattr__(decision, "dimensions", decision.dimensions[:-1])
        with self.assertRaisesRegex(PreflightError, "REALIZATION_DECISION_MISMATCH"):
            scheduled(self.resolver, self.plan)
        with self.assertRaisesRegex(PreflightError, "PREFLIGHT_DIGEST_MISMATCH"):
            self.resolver.verify_snapshot(self.snapshot)

    def test_rehashing_cannot_make_blocked_run_eligible(self):
        closed = build(self.plan)
        forged = []
        for original, allowed in zip(closed.snapshot.decisions, self.snapshot.decisions):
            candidate = replace(original, dimensions=allowed.dimensions, eligible=True, blocking_reasons=())
            pin_value = digest("scnlu-v2-realization-decision-v1", candidate, "decision_sha256")
            forged.append(replace(candidate, decision_sha256=pin_value))
        modified = replace(closed.snapshot, decisions=tuple(forged))
        signed = replace(modified, snapshot_sha256=digest(
            "scnlu-v2-preflight-snapshot-v1", modified, "snapshot_sha256",
        ))
        with self.assertRaises(PreflightError):
            closed.verify_snapshot(signed)
        with self.assertRaises(PreflightError):
            scheduled(closed, self.plan)

    def test_stale_plan_run_policy_catalog_and_schedule(self):
        approval = approve(self.plan, OPEN)
        other = verified(replace(CELL, count=2), all_labels("unknown"), seed=13)
        for candidate in (
            build(other, OPEN).snapshot, build(self.plan).snapshot,
            replace(self.snapshot, snapshot_sha256="f" * 64),
            PreflightResolver(self.plan, policy=OPEN,
                              approval=replace(approval, run_spec_sha256="f" * 64)).snapshot,
            PreflightResolver(self.plan, policy=OPEN,
                              approval=replace(approval, scenario_catalog_sha256="f" * 64)).snapshot,
        ):
            with self.subTest(digest=candidate.snapshot_sha256), self.assertRaises(PreflightError):
                self.resolver.verify_snapshot(candidate)
        for handle in (other.handle_for(1), self.plan.handle_for(2), self.snapshot.decisions[0]):
            with self.assertRaises(PlanIntegrityError):
                self.resolver.resolve(handle, scheduled_item_id="plan-item-000001", scheduled_sequence=1)
        with self.assertRaises(TypeError):
            self.resolver.resolve(self.plan.handle_for(1), scheduled_item_id="plan-item-000001",
                                  scheduled_sequence=1, decision=self.snapshot.decisions[0])
