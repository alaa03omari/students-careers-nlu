import hashlib
import json
import unittest
from copy import deepcopy
from dataclasses import FrozenInstanceError, replace

from src.data.generation.v2_messages.contracts import ApprovedPlanReference, PlanItemHandle
from src.data.generation.v2_messages.integrity import PlanIntegrityError, VerifiedPlanSnapshot
from src.data.generation.v2_planner import (
    GenerationPlannerConfig, MessageProfile, PlanCell, build_generation_plan,
)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def fixture(seed=11):
    return build_generation_plan(GenerationPlannerConfig(3, seed, (
        PlanCell(
            2, MessageProfile("mixed", "unknown", "mixed_arabic_latin", "mixed"),
            ("anxiety", "excitement"), ("no_task", "ask_salary"), ("greeting", "question"),
            "long", 1, segment_is_social=(True, False),
        ),
        PlanCell(
            1, MessageProfile("english", "not_applicable", "latin_script", "standard_english"),
            ("neutral",), ("compare_paths",), ("request",), "short", 3, 3,
        ),
    )))


class Exports:
    """Only the two supported planner interfaces, with independently mutable test inputs."""

    def __init__(self, manifest):
        self.manifest = manifest
        self.encoded = canonical(manifest)

    def to_manifest_dict(self):
        return self.manifest

    def to_json(self):
        return self.encoded


class ManifestIntegrityTests(unittest.TestCase):
    def setUp(self):
        # Pin a separate, untouched baseline before supplying any candidate exports.
        self.plan = fixture()
        self.baseline = json.loads(self.plan.to_json())
        self.approval = ApprovedPlanReference(
            expected_plan_sha256=self.baseline["plan_sha256"],
            expected_manifest_version="scnlu-v2-generation-manifest-v2",
            expected_planner_algorithm_version="scnlu-v2-generation-planner-v3",
            expected_target_count=3,
            approval_reference="test-approval",
        )

    def assert_invalid(self, plan, code, **approval_changes):
        with self.assertRaises(PlanIntegrityError) as error:
            VerifiedPlanSnapshot(plan, approval=replace(self.approval, **approval_changes))
        self.assertEqual(error.exception.code, code)

    def assert_bad_shape(self, manifest, code):
        # Exercise structural validation even if an invalid export has a matching pin.
        manifest.pop("plan_sha256")
        manifest["plan_sha256"] = digest(manifest)
        self.assert_invalid(Exports(manifest), code, expected_plan_sha256=manifest["plan_sha256"])

    def test_official_plan_and_complete_item_bindings(self):
        snapshot = VerifiedPlanSnapshot(self.plan, approval=self.approval)
        self.assertEqual(snapshot.canonical_manifest_json, self.plan.to_json())
        self.assertEqual(snapshot.plan_sha256, self.approval.expected_plan_sha256)
        self.assertEqual(snapshot.target_count, 3)
        self.assertEqual(snapshot.approval_reference, "test-approval")
        for sequence, original in enumerate(self.baseline["items"], 1):
            expected_hash = digest({"domain": "scnlu-v2-plan-item-v1", "payload": original})
            expected_id = f"plan-item-{sequence:06d}"
            handle = snapshot.handle_for(sequence)
            self.assertEqual(handle, PlanItemHandle(snapshot.plan_sha256, expected_id, sequence, expected_hash))
            item = snapshot.resolve(handle, scheduled_item_id=expected_id, scheduled_sequence=sequence)
            self.assertIs(item, snapshot.items[sequence - 1])
            self.assertEqual(item.canonical_item_json, canonical(original))
            self.assertEqual(item.item_sha256, expected_hash)
        # Even repeated quota cells have distinct identities.
        self.assertEqual(len({item.item_sha256 for item in snapshot.items}), 3)

    def test_snapshot_detaches_exports_and_cannot_be_replaced_with_raw_items(self):
        source = Exports(self.baseline)
        snapshot = VerifiedPlanSnapshot(source, approval=self.approval)
        first = snapshot.handle_for(1)
        source.manifest["items"][0]["segments"].clear()
        source.encoded = "{}"
        self.assertEqual(snapshot.canonical_manifest_json, self.plan.to_json())
        stored = snapshot.resolve(first, scheduled_item_id="plan-item-000001", scheduled_sequence=1)
        original = self.plan.to_manifest_dict()["items"][0]
        self.assertEqual(json.loads(stored.canonical_item_json), original)
        with self.assertRaises(FrozenInstanceError):
            snapshot.plan_sha256 = "0" * 64
        with self.assertRaises(TypeError):
            snapshot.items[0] = stored
        with self.assertRaises(FrozenInstanceError):
            stored.canonical_item_json = "{}"
        with self.assertRaises(TypeError):
            replace(snapshot, items=())

    def test_approval_required_and_pinned_separately(self):
        with self.assertRaisesRegex(PlanIntegrityError, "PLAN_APPROVAL_REFERENCE_MISSING"):
            VerifiedPlanSnapshot(self.plan, approval=None)
        with self.assertRaises(ValueError):
            replace(self.approval, expected_plan_sha256="A" * 64)
        self.assert_invalid(self.plan, "PLAN_DIGEST_MISMATCH", expected_plan_sha256="0" * 64)
        self.assert_invalid(self.plan, "PLAN_ITEM_COUNT_MISMATCH", expected_target_count=4)
        self.assert_invalid(self.plan, "PLAN_VERSION_UNSUPPORTED", expected_manifest_version="future")
        self.assert_invalid(self.plan, "PLAN_VERSION_UNSUPPORTED", expected_planner_algorithm_version="old")
        self.assert_invalid(fixture(seed=12), "PLAN_DIGEST_MISMATCH")

    def test_reject_inconsistent_or_noncanonical_exports(self):
        for encoded in (
            "{}", "not-json", self.plan.to_json() + "\n",
            self.plan.to_json().replace('"sequence":1', '"sequence":true', 1),
            self.plan.to_json().replace('"sequence":1', '"sequence":1,"sequence":1', 1),
        ):
            with self.subTest(prefix=encoded[:20]):
                source = Exports(self.baseline)
                source.encoded = encoded
                self.assert_invalid(source, "PLAN_SERIALIZATION_INCONSISTENT")

    def test_embedded_digest_cannot_override_trusted_pin(self):
        for bad in (None, "", "not-hex", "0" * 64):
            with self.subTest(digest=bad):
                self.assert_invalid(Exports({**self.baseline, "plan_sha256": bad}), "PLAN_DIGEST_MISMATCH")
        missing = dict(self.baseline)
        del missing["plan_sha256"]
        self.assert_invalid(Exports(missing), "PLAN_MANIFEST_INVALID")

    def test_tampering_with_or_without_recomputing_manifest_digest(self):
        index = next(i for i, item in enumerate(self.baseline["items"]) if len(item["segments"]) == 2)
        for path, value in (
            (("message_profile", "dialect"), "msa"),
            (("message_profile", "orthography"), "unknown"),
            (("emotion_labels",), ["excitement", "anxiety"]),
            (("segments", 1, "intent"), "ask_tuition_fees"),
            (("segments", 1, "dialogue_act"), "request"),
            (("segments", 0, "is_social"), False),
            (("length_class",), "short"),
            (("slot_target_count",), 2),
            (("comparison_participant_count",), 2),
            (("social_mode",), "task_only"),
            (("complexity", "simple"), True),
        ):
            with self.subTest(path=path):
                changed = deepcopy(self.baseline)
                parent = changed["items"][index]
                for part in path[:-1]:
                    parent = parent[part]
                parent[path[-1]] = value
                self.assert_invalid(Exports(changed), "PLAN_DIGEST_MISMATCH")
                del changed["plan_sha256"]
                changed["plan_sha256"] = digest(changed)
                self.assert_invalid(Exports(changed), "PLAN_DIGEST_MISMATCH")

    def test_non_item_fields_are_digest_bound(self):
        for key in ("configuration", "allocations", "runtime"):
            with self.subTest(key=key):
                changed = deepcopy(self.baseline)
                changed[key].clear()
                self.assert_invalid(Exports(changed), "PLAN_DIGEST_MISMATCH")

    def test_swapping_complete_payloads_under_correct_ids_and_sequences(self):
        changed = deepcopy(self.baseline)
        items = changed["items"]
        first = next(item for item in items if item["length_class"] == "short")
        other = next(item for item in items if item["length_class"] == "long")
        for key in first.keys() - {"plan_item_id", "sequence"}:
            first[key], other[key] = other[key], first[key]
        # Shape, scheduled IDs and aggregate counts survive the swap.
        del changed["plan_sha256"]
        changed["plan_sha256"] = digest(changed)
        self.assert_invalid(Exports(changed), "PLAN_DIGEST_MISMATCH")

    def test_unsupported_versions_rejected_even_if_reference_matches(self):
        for name in ("manifest_version", "planner_algorithm_version"):
            with self.subTest(name=name):
                data = deepcopy(self.baseline)
                data[name] = "future"
                del data["plan_sha256"]
                data["plan_sha256"] = digest(data)
                self.assert_invalid(
                    Exports(data), "PLAN_VERSION_UNSUPPORTED",
                    expected_plan_sha256=data["plan_sha256"], **{"expected_" + name: "future"},
                )

    def test_missing_duplicated_reordered_and_misidentified_items(self):
        items = self.baseline["items"]
        for changed, code in (
            (items[:-1], "PLAN_ITEM_COUNT_MISMATCH"),
            (items + items[:1], "PLAN_ITEM_COUNT_MISMATCH"),
            ([items[0], items[0], items[2]], "PLAN_ITEM_ID_DUPLICATED"),
            (items[::-1], "PLAN_ITEM_SEQUENCE_INVALID"),
            ([dict(items[0], sequence=2), *items[1:]], "PLAN_ITEM_SEQUENCE_INVALID"),
            ([dict(items[0], plan_item_id="foreign"), *items[1:]], "PLAN_ITEM_SEQUENCE_INVALID"),
        ):
            with self.subTest(code=code):
                self.assert_bad_shape({**self.baseline, "items": changed}, code)
        self.assert_bad_shape({**self.baseline, "target_count": True}, "PLAN_ITEM_COUNT_MISMATCH")
        self.assert_bad_shape({**self.baseline, "configuration": {}}, "PLAN_ITEM_COUNT_MISMATCH")

    def test_invalid_item_shapes_are_not_coerced(self):
        first = self.baseline["items"][0]
        segment = first["segments"][0]
        for fields in (
            {"sequence": True}, {"extra": "unexpected"}, {"slot_target_count": "1"},
            {"emotion_labels": []}, {"emotion_labels": ["invalid"]}, {"message_profile": {}},
            {"complexity": {}}, {"complexity": dict(first["complexity"], long=1)},
            {"segments": []}, {"segments": [dict(segment, ordinal=0)]},
            {"segments": [dict(segment, is_social=1)]}, {"segments": [dict(segment, extra=False)]},
        ):
            with self.subTest(fields=fields):
                data = deepcopy(self.baseline)
                data["items"][0].update(fields)
                self.assert_bad_shape(data, "PLAN_ITEM_INVALID")
        data = deepcopy(self.baseline)
        del data["items"][0]["segments"][0]["is_social"]
        self.assert_bad_shape(data, "PLAN_ITEM_INVALID")

    def test_handle_and_schedule_must_agree_on_every_binding(self):
        snapshot = VerifiedPlanSnapshot(self.plan, approval=self.approval)
        first, second = snapshot.handle_for(1), snapshot.handle_for(2)
        for handle in (
            second, replace(first, sequence=2), replace(first, plan_item_id=second.plan_item_id),
            replace(first, plan_sha256="0" * 64), replace(first, item_sha256=second.item_sha256),
            snapshot.items[0], self.baseline["items"][0], None,
        ):
            with self.subTest(handle=handle), self.assertRaises(PlanIntegrityError):
                snapshot.resolve(handle, scheduled_item_id=first.plan_item_id, scheduled_sequence=1)
        for sequence, item_id in (
            (1, second.plan_item_id), (2, first.plan_item_id), (2, second.plan_item_id),
            (0, first.plan_item_id), (True, first.plan_item_id), (4, first.plan_item_id),
        ):
            with self.subTest(sequence=sequence, item_id=item_id), self.assertRaises(PlanIntegrityError):
                snapshot.resolve(first, scheduled_item_id=item_id, scheduled_sequence=sequence)

    def test_stale_handle_rejected_even_for_identical_items(self):
        old = VerifiedPlanSnapshot(self.plan, approval=self.approval)
        # Different explicit validation targets change the plan digest but not its items.
        data = deepcopy(self.baseline)
        data["configuration"]["structure_targets"] = {"short": 1}
        del data["plan_sha256"]
        data["plan_sha256"] = digest(data)
        new = VerifiedPlanSnapshot(
            Exports(data), approval=replace(self.approval, expected_plan_sha256=data["plan_sha256"])
        )
        self.assertEqual(old.items, tuple(replace(i, plan_sha256=old.plan_sha256) for i in new.items))
        with self.assertRaisesRegex(PlanIntegrityError, "PLAN_DIGEST_MISMATCH"):
            new.resolve(old.handle_for(1), scheduled_item_id="plan-item-000001", scheduled_sequence=1)
