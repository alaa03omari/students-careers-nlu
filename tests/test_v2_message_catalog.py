import copyreg
import gc
import hashlib
import io
import json
import pickle
import unittest
from copy import copy, deepcopy
from dataclasses import FrozenInstanceError, replace
from weakref import ref

from src.data.generation.v2_messages.catalog import (
    ApprovedScenarioCatalog, CatalogError, ScenarioCatalog, ScenarioDescriptor,
)
from src.data.taxonomy import ComparisonEntityType, IntentTypeV2, SlotTypeV2


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def fixture():
    return ScenarioCatalog((
        ScenarioDescriptor("goal.salary", "objective", "ask_salary"),
        ScenarioDescriptor("goal.compare", "objective", "compare_paths"),
        ScenarioDescriptor("stage-1", "stage", "undergraduate", excludes=("topic-2", "stage-2")),
        ScenarioDescriptor("stage-2", "stage", "graduate"),
        ScenarioDescriptor("topic-1", "topic", "first_job", ("ask_salary", "ask_job_requirements")),
        ScenarioDescriptor("topic-2", "topic", "doctoral_study"),
        ScenarioDescriptor("family-1", "entity_family", "job_title"),
        ScenarioDescriptor("family-2", "entity_family", "country"),
        ScenarioDescriptor("path-1", "participant_family", "job"),
        ScenarioDescriptor("path-2", "participant_family", "major"),
        ScenarioDescriptor("constraint-1", "constraint", "budget", ("ask_tuition_fees",)),
    ))


class DescriptorTests(unittest.TestCase):
    def test_all_canonical_objectives_and_entity_families(self):
        for dimension, taxonomy in (
            ("objective", IntentTypeV2), ("entity_family", SlotTypeV2),
            ("participant_family", ComparisonEntityType),
        ):
            for member in taxonomy:
                with self.subTest(dimension=dimension, value=member.value):
                    descriptor = ScenarioDescriptor("ref-1", dimension, member.value)
                    self.assertEqual(descriptor.value, member.value)

    def test_taxonomy_and_compatibility_restrictions(self):
        for dimension, value, allowed in (
            ("objective", "ask_rent", ()), ("entity_family", "job", ()),
            ("participant_family", "university", ()), ("participant_family", "job_title", ()),
            ("topic", "career", ("invented",)), ("stage", "graduate", ("no_task", "no_task")),
            ("objective", "ask_salary", ("ask_salary", "ask_career_path")),
            ("participant_family", "industry", ("ask_salary",)), ("unknown_axis", "study", ()),
        ):
            with self.subTest(value=value, allowed=allowed), self.assertRaises(ValueError):
                ScenarioDescriptor("test-1", dimension, value, allowed)

    def test_other_descriptors_cannot_relabel_known_or_unknown_values(self):
        for dimension, known in (
            ("other_language", "english"), ("other_dialect", "msa"),
            ("other_orthography", "arabizi"), ("other_script_style", "latin_script"),
            ("other_emotion", "neutral"), ("other_dialogue_act", "request"),
        ):
            for value in (known, "unknown", "other", "not_applicable"):
                with self.subTest(dimension=dimension, value=value), self.assertRaises(ValueError):
                    ScenarioDescriptor("external-1", dimension, value)
        descriptor = ScenarioDescriptor("external-1", "other_language", "french")
        self.assertEqual(descriptor.value, "french")

    def test_no_free_text_templates_annotations_or_coercion(self):
        for value in ("", " ", "x\n", "one two", "{topic}", "a/b", "A", "x" * 97, 1, True, b"x", None):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    ScenarioDescriptor(value, "stage", "graduate")
                with self.assertRaises(ValueError):
                    ScenarioDescriptor("stage-1", "stage", value)
        for extras in (
            {"template": "{topic}"}, {"message": "x"}, {"annotations": {}}, {"slots": ()},
            {"prompt": "x"}, {"approved": True}, {"descriptor_sha256": "a" * 64},
            {"compatible_intents": ["no_task"]}, {"excludes": {"stage-2"}},
        ):
            with self.subTest(fields=extras), self.assertRaises(ValueError):
                ScenarioDescriptor("stage-1", "stage", "graduate", **extras)

    def test_reject_duplicate_ids_semantic_aliases_and_dangling_references(self):
        stage = ScenarioDescriptor("stage-1", "stage", "graduate")
        for values in (
            (), [stage], (stage, stage), (stage, replace(stage, value="applicant")),
            (stage, replace(stage, descriptor_id="alias")), (replace(stage, excludes=("missing",)),),
            ({"descriptor_id": "fake"},),
        ):
            with self.subTest(values=values), self.assertRaises(ValueError):
                ScenarioCatalog(values)
        for excludes in (("stage-1",), ("other-1", "other-1")):
            with self.assertRaises(ValueError):
                replace(stage, excludes=excludes)


class CatalogTests(unittest.TestCase):
    def setUp(self):
        self.source = fixture()
        self.pin = self.source.scenario_catalog_sha256
        self.approved = ApprovedScenarioCatalog(self.source, expected_catalog_sha256=self.pin)

    def test_canonical_roundtrip_and_independent_hashes(self):
        encoded = self.source.to_json()
        self.assertEqual(encoded, self.approved.to_json())
        self.assertEqual(ScenarioCatalog.from_json(encoded), self.source)
        self.assert_unapproved_round_trip(ScenarioCatalog.from_json(self.approved.to_json()))
        data = json.loads(encoded)
        self.assertEqual(encoded, canonical(data))
        self.assertEqual(data["catalog_version"], "scnlu-v2-scenario-catalog-v1")
        claimed = data.pop("scenario_catalog_sha256")
        self.assertEqual(claimed, self.pin)
        self.assertEqual(claimed, digest(data))
        ids = [entry["descriptor_id"] for entry in data["descriptors"]]
        self.assertEqual(ids, sorted(ids))
        for entry in data["descriptors"]:
            pin = entry.pop("descriptor_sha256")
            self.assertEqual(pin, digest({"domain": "scnlu-v2-scenario-descriptor-v1", "payload": entry}))
            resolved = self.approved.descriptor(entry["descriptor_id"], expected_sha256=pin)
            self.assertEqual(resolved.descriptor_sha256, pin)

    def test_input_order_and_reference_order_do_not_change_hashes(self):
        reordered = ScenarioCatalog(tuple(
            replace(d, compatible_intents=d.compatible_intents[::-1], excludes=d.excludes[::-1])
            for d in reversed(self.source.descriptors)
        ))
        self.assertEqual(self.source.to_json(), reordered.to_json())
        self.assertEqual(self.pin, reordered.scenario_catalog_sha256)

    def test_compatible_combinations_have_no_sentence_or_order_requirement(self):
        for group in (
            ("stage-1", "goal.salary", "topic-1", "family-1", "family-2"),
            ("goal.compare", "path-1", "path-2"), ("stage-2", "topic-2"), ("topic-1",),
        ):
            self.approved.validate_combination(group)
            self.approved.validate_combination(group[::-1])

    def test_conflicts_unknown_references_and_duplicate_combinations(self):
        for group in (
            (), ["topic-1"], ("stage-1", "stage-1"), ("unknown-id",), (None,),
            ("stage-1", "topic-2"), ("topic-2", "stage-1"), ("goal.salary", "path-1"),
            ("goal.compare", "topic-1"), ("topic-1", "constraint-1"),
            ("goal.salary", "goal.compare"),
        ):
            with self.subTest(group=group), self.assertRaises(ValueError):
                self.approved.validate_combination(group)

    def test_string_subclasses_cannot_bypass_exclusions(self):
        class TypedID(str):
            def __hash__(self):
                return hash((str(self),))

        class UnequalID(str):
            __hash__ = str.__hash__

            def __eq__(self, other):
                return False

        for kind in (TypedID, UnequalID):
            topic = kind("topic-2")
            for group in (("stage-1", topic), (topic, "stage-1")):
                with self.subTest(kind=kind, group=group):
                    with self.assertRaisesRegex(CatalogError, "Incompatible descriptors"):
                        self.approved.validate_combination(group)
            with self.assertRaisesRegex(CatalogError, "Duplicate descriptor reference"):
                self.approved.validate_combination(("topic-2", topic))
            self.approved.validate_combination(("stage-2", topic))

    def test_reject_stale_or_missing_descriptor_and_invalid_approval(self):
        for pin in (None, "", "a" * 63, "A" * 64, b"a" * 64, "0" * 64):
            with self.subTest(pin=pin), self.assertRaises(ValueError):
                ApprovedScenarioCatalog(self.source, expected_catalog_sha256=pin)
        with self.assertRaises(CatalogError):
            self.approved.descriptor("missing")
        actual = self.approved.descriptor("stage-1")
        with self.assertRaises(CatalogError):
            self.approved.descriptor("stage-2", expected_sha256=actual.descriptor_sha256)
        with self.assertRaises(ValueError):
            self.approved.descriptor("stage-1", expected_sha256="invalid")
        with self.assertRaises(TypeError):
            ApprovedScenarioCatalog(self.source)

    def test_changed_rehashed_or_extra_descriptor_is_not_authorized(self):
        topic = self.approved.descriptor("topic-1")
        for fields in (
            {"value": "part_time"}, {"dimension": "motivation"}, {"descriptor_id": "renamed"},
            {"compatible_intents": ("ask_salary",)}, {"excludes": ("topic-2",)},
        ):
            changed = replace(topic, **fields)
            self.assertNotEqual(changed.descriptor_sha256, topic.descriptor_sha256)
            modified = ScenarioCatalog(tuple(changed if d == topic else d for d in self.source.descriptors))
            self.assertNotEqual(modified.scenario_catalog_sha256, self.pin)
            restored = ScenarioCatalog.from_json(modified.to_json())
            with self.assertRaisesRegex(CatalogError, "approval mismatch"):
                ApprovedScenarioCatalog(restored, expected_catalog_sha256=self.pin)
        extra = ScenarioDescriptor("stage-3", "stage", "applicant")
        with self.assertRaises(CatalogError):
            ApprovedScenarioCatalog(ScenarioCatalog((*self.source.descriptors, extra)),
                                    expected_catalog_sha256=self.pin)

    def test_wire_rejects_bad_digests_duplicate_json_keys_and_noncanonical_data(self):
        encoded = self.source.to_json()
        bad = [encoded + "\n", encoded.encode(), "[]", "{", "{}",
               encoded.replace('"descriptors":', '"descriptors":[],"descriptors":', 1)]
        for key, value in (
            ("scenario_catalog_sha256", "0" * 64), ("catalog_version", "future"),
            ("approved", True), ("descriptors", []),
        ):
            bad.append(canonical({**self.source.to_catalog_dict(), key: value}))
        for key, value in (("descriptor_sha256", "0" * 64), ("message", "x"), ("value", "altered")):
            body = self.source.to_catalog_dict()
            del body["scenario_catalog_sha256"]
            body["descriptors"][0][key] = value
            bad.append(canonical({**body, "scenario_catalog_sha256": digest(body)}))
        for index, value in enumerate(bad):
            with self.subTest(index=index), self.assertRaises(ValueError):
                ScenarioCatalog.from_json(value)

    def test_approved_catalog_cannot_be_reinitialized_through_an_alias(self):
        alias = self.approved
        original = self.approved.to_json()
        changed = ScenarioCatalog((ScenarioDescriptor("stage-1", "stage", "applicant"),))
        with self.assertRaises(CatalogError):
            alias.__init__(changed, expected_catalog_sha256=changed.scenario_catalog_sha256)
        with self.assertRaises(CatalogError):
            self.approved.__init__(self.source, expected_catalog_sha256=self.pin)
        for reference in (alias, self.approved):
            self.assertEqual(reference.scenario_catalog_sha256, self.pin)
            self.assertEqual(reference.to_json(), original)
            self.assertEqual(reference.descriptor("stage-1").value, "undergraduate")

    def test_state_restoration_cannot_replace_an_approved_instance(self):
        original = self.approved.to_json()
        changed = ScenarioCatalog((ScenarioDescriptor("stage-1", "stage", "applicant"),))
        other = ApprovedScenarioCatalog(changed, expected_catalog_sha256=changed.scenario_catalog_sha256)
        with self.assertRaises(CatalogError):
            self.approved.__setstate__(other.__getstate__())
        self.assertEqual(self.approved.to_json(), original)

    def assert_unapproved_round_trip(self, restored):
        self.assertIs(type(restored), ScenarioCatalog)
        self.assertEqual(restored.to_json(), self.source.to_json())
        self.assertFalse(hasattr(restored, "descriptor"))
        self.assertFalse(hasattr(restored, "validate_combination"))
        with self.assertRaisesRegex(CatalogError, "approval mismatch"):
            ApprovedScenarioCatalog(restored, expected_catalog_sha256="0" * 64)
        approved = ApprovedScenarioCatalog(restored, expected_catalog_sha256=self.pin)
        self.assertEqual(approved.descriptor("stage-1").value, "undergraduate")
        with self.assertRaisesRegex(CatalogError, "Incompatible descriptors"):
            approved.validate_combination(("stage-1", "topic-2"))
        self.assertEqual(self.approved.to_json(), self.source.to_json())

    def test_pickle_round_trips_preserve_data_without_approval(self):
        for protocol in range(pickle.HIGHEST_PROTOCOL + 1):
            with self.subTest(protocol=protocol):
                restored = pickle.loads(pickle.dumps(self.approved, protocol=protocol))
                self.assert_unapproved_round_trip(restored)

    def test_copy_and_deepcopy_preserve_data_without_approval(self):
        for copier in (copy, deepcopy):
            with self.subTest(copier=copier.__name__):
                self.assert_unapproved_round_trip(copier(self.approved))

    def test_authoring_catalog_round_trips_remain_unapproved(self):
        for protocol in range(pickle.HIGHEST_PROTOCOL + 1):
            with self.subTest(protocol=protocol):
                self.assert_unapproved_round_trip(pickle.loads(pickle.dumps(self.source, protocol=protocol)))
        for copier in (copy, deepcopy):
            with self.subTest(copier=copier.__name__):
                self.assert_unapproved_round_trip(copier(self.source))
        self.assert_unapproved_round_trip(self.approved.as_unapproved())

    def test_legacy_reconstruction_cannot_approve_even_matching_state(self):
        restored = object.__new__(ApprovedScenarioCatalog)
        restored.__setstate__(self.approved.__getstate__())
        with self.assertRaisesRegex(CatalogError, "Missing catalog approval"):
            restored.descriptor("stage-1")
        self.assert_unapproved_round_trip(restored.as_unapproved())

    def test_legacy_reconstruction_stores_the_validated_state(self):
        class ChangingState(list):
            def __init__(self, state):
                super().__init__(state)
                self.iterations = 0

            def __iter__(self):
                self.iterations += 1
                if self.iterations > 1:
                    return iter(("invalid", b"invalid"))
                return super().__iter__()

        restored = object.__new__(ApprovedScenarioCatalog)
        restored.__setstate__(ChangingState(self.approved.__getstate__()))
        with self.assertRaisesRegex(CatalogError, "Missing catalog approval"):
            restored.descriptor("stage-1")
        self.assert_unapproved_round_trip(restored.as_unapproved())

    def test_legacy_pickle_restores_data_without_approval(self):
        changed = ScenarioCatalog(tuple(
            replace(d, value="applicant", excludes=()) if d.descriptor_id == "stage-1" else d
            for d in self.source.descriptors
        ))
        body = changed.to_catalog_dict()
        pin = body.pop("scenario_catalog_sha256")
        for state, expected in (
            (self.approved.__getstate__(), self.source),
            ([pin, canonical(body).encode("utf-8")], changed),
        ):
            for protocol in range(pickle.HIGHEST_PROTOCOL + 1):
                with self.subTest(changed=expected is changed, protocol=protocol):
                    class LegacyPickler(pickle.Pickler):
                        def reducer_override(self, obj):
                            if obj is self_catalog:
                                if protocol < 2:
                                    return getattr(copyreg, "_reconstructor"), (ApprovedScenarioCatalog, object, None), state
                                return getattr(copyreg, "__newobj__"), (ApprovedScenarioCatalog,), state
                            return NotImplemented

                    self_catalog = self.approved
                    buffer = io.BytesIO()
                    LegacyPickler(buffer, protocol=protocol).dump(self_catalog)
                    restored = pickle.loads(buffer.getvalue())
                    with self.assertRaisesRegex(CatalogError, "Missing catalog approval"):
                        restored.validate_combination(("stage-1", "topic-2"))
                    self.assertEqual(restored.as_unapproved().to_json(), expected.to_json())
                    if expected is changed:
                        with self.assertRaisesRegex(CatalogError, "approval mismatch"):
                            ApprovedScenarioCatalog(restored.as_unapproved(), expected_catalog_sha256=self.pin)
                    else:
                        approved = ApprovedScenarioCatalog(restored.as_unapproved(), expected_catalog_sha256=self.pin)
                        for pair in (("stage-1", "topic-2"), ("topic-2", "stage-1")):
                            with self.assertRaisesRegex(CatalogError, "Incompatible descriptors"):
                                approved.validate_combination(pair)

    def test_recomputed_replacement_state_cannot_approve_content_or_remove_exclusions(self):
        changed = ScenarioCatalog(tuple(
            replace(d, value="applicant", excludes=()) if d.descriptor_id == "stage-1" else d
            for d in self.source.descriptors
        ))
        body = changed.to_catalog_dict()
        del body["scenario_catalog_sha256"]
        state = [digest(body), canonical(body).encode("utf-8")]
        restored = object.__new__(ApprovedScenarioCatalog)
        restored.__setstate__(state)
        pair = ("stage-1", "topic-2")
        for operation in (
            lambda: restored.descriptor("stage-1"), lambda: restored.validate_combination(pair),
            lambda: restored.scenario_catalog_sha256, restored.to_json, restored.to_catalog_dict,
            lambda: copy(restored), lambda: deepcopy(restored), lambda: pickle.dumps(restored),
        ):
            with self.subTest(operation=operation), self.assertRaisesRegex(CatalogError, "Missing catalog approval"):
                operation()
        draft = restored.as_unapproved()
        self.assertEqual(draft.to_json(), changed.to_json())
        with self.assertRaisesRegex(CatalogError, "approval mismatch"):
            ApprovedScenarioCatalog(draft, expected_catalog_sha256=self.pin)
        self.assertEqual(self.approved.descriptor("stage-1").value, "undergraduate")
        with self.assertRaisesRegex(CatalogError, "Incompatible descriptors"):
            self.approved.validate_combination(pair)

    def test_reject_invalid_legacy_state(self):
        pin, body = self.approved.__getstate__()
        noncanonical = body + b" "
        invalid_utf8 = b"\xff"
        for state in ([pin, body + b" "], ["0" * 64, body], [pin, bytearray(body)],
                      [hashlib.sha256(b"{}").hexdigest(), b"{}"],
                      [hashlib.sha256(noncanonical).hexdigest(), noncanonical],
                      [hashlib.sha256(invalid_utf8).hexdigest(), invalid_utf8], [pin], None):
            with self.subTest(state_type=type(state)), self.assertRaises(CatalogError):
                object.__new__(ApprovedScenarioCatalog).__setstate__(state)

    def test_swapped_self_consistent_catalog_cannot_authorize_lookups(self):
        changed = ScenarioCatalog((ScenarioDescriptor("stage-1", "stage", "applicant"),))
        other = ApprovedScenarioCatalog(changed, expected_catalog_sha256=changed.scenario_catalog_sha256)
        object.__setattr__(self.approved, "_canonical_body", other._canonical_body)
        with self.assertRaisesRegex(CatalogError, "integrity mismatch"):
            self.approved.descriptor("stage-1")
        with self.assertRaisesRegex(CatalogError, "integrity mismatch"):
            self.approved.validate_combination(("stage-1",))
        with self.assertRaisesRegex(CatalogError, "integrity mismatch"):
            self.approved.to_json()

    def test_paired_body_and_digest_substitution_fails_through_existing_references(self):
        alias = self.approved
        lookup = alias.descriptor
        check = alias.validate_combination
        pair = ("stage-1", "topic-2")
        self.assertEqual(lookup("stage-1").value, "undergraduate")
        with self.assertRaisesRegex(CatalogError, "Incompatible descriptors"):
            check(pair)

        changed = ScenarioCatalog(tuple(
            replace(d, value="applicant", excludes=()) if d.descriptor_id == "stage-1" else d
            for d in self.source.descriptors
        ))
        other = ApprovedScenarioCatalog(changed, expected_catalog_sha256=changed.scenario_catalog_sha256)
        other.validate_combination(pair)
        replacement = other.descriptor("stage-1")
        self.assertEqual(replacement.value, "applicant")
        independent = ApprovedScenarioCatalog(deepcopy(alias), expected_catalog_sha256=self.pin)

        object.__setattr__(self.approved, "_canonical_body", other._canonical_body)
        object.__setattr__(self.approved, "scenario_catalog_sha256", other.scenario_catalog_sha256)
        replacement_pin = replacement.descriptor_sha256
        for name, operation in (
            ("lookup", lambda: lookup("stage-1")),
            ("replacement pin", lambda: alias.descriptor("stage-1", expected_sha256=replacement_pin)),
            ("exclusion", lambda: check(pair)),
            ("reversed exclusion", lambda: self.approved.validate_combination(pair[::-1])),
            ("digest", lambda: alias.scenario_catalog_sha256),
            ("dictionary", alias.to_catalog_dict), ("JSON", alias.to_json),
            ("unapproved", alias.as_unapproved), ("pickle", lambda: pickle.dumps(alias)),
            ("state", alias.__getstate__), ("copy", lambda: copy(alias)),
            ("deepcopy", lambda: deepcopy(alias)),
        ):
            with self.subTest(path=name), self.assertRaisesRegex(CatalogError, "integrity mismatch"):
                operation()
        self.assertEqual(independent.to_json(), self.source.to_json())
        with self.assertRaisesRegex(CatalogError, "Incompatible descriptors"):
            independent.validate_combination(pair)
        self.assertEqual(other.to_json(), changed.to_json())

    def test_equal_catalogs_have_independent_approval_lifetimes(self):
        duplicate = ApprovedScenarioCatalog(self.source, expected_catalog_sha256=self.pin)
        self.assertEqual(duplicate, self.approved)
        self.assertIsNot(duplicate, self.approved)
        reference = ref(duplicate)
        del duplicate
        gc.collect()
        self.assertIsNone(reference())
        self.assertEqual(self.approved.to_json(), self.source.to_json())

    def test_matching_fields_alone_do_not_establish_approval(self):
        unbound = object.__new__(ApprovedScenarioCatalog)
        object.__setattr__(unbound, "_canonical_body", self.approved._canonical_body)
        object.__setattr__(unbound, "scenario_catalog_sha256", self.pin)
        with self.assertRaisesRegex(CatalogError, "Missing catalog approval"):
            unbound.descriptor("stage-1")
        with self.assertRaisesRegex(CatalogError, "Missing catalog approval"):
            deepcopy(unbound)

    def test_removing_both_fields_cannot_reset_an_existing_approval(self):
        other = ScenarioCatalog((ScenarioDescriptor("stage-1", "stage", "applicant"),))
        object.__delattr__(self.approved, "_canonical_body")
        object.__delattr__(self.approved, "scenario_catalog_sha256")
        with self.assertRaises(CatalogError):
            self.approved.__init__(other, expected_catalog_sha256=other.scenario_catalog_sha256)

    def test_frozen_and_independent_after_approval(self):
        encoded = self.approved.to_json()
        returned = self.approved.descriptor("stage-1")
        with self.assertRaises(FrozenInstanceError):
            returned.value = "changed"
        with self.assertRaises(FrozenInstanceError):
            self.approved.scenario_catalog_sha256 = "0" * 64
        with self.assertRaises(TypeError):
            self.source.descriptors[0] = returned
        with self.assertRaises(TypeError):
            returned.excludes[0] = "replacement"
        with self.assertRaises(TypeError):
            self.approved._canonical_body[0] = 0
        exported = self.approved.to_catalog_dict()
        exported["descriptors"][0]["excludes"].append("changed")
        exported["descriptors"].clear()
        object.__setattr__(returned, "value", "changed")
        object.__setattr__(self.source.descriptors[0], "value", "changed")
        self.assertEqual(self.approved.to_json(), encoded)
        self.assertEqual(self.approved.descriptor("stage-1").value, "undergraduate")
