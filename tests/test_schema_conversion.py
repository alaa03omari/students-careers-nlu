import hashlib
import json
import unittest

from src.data.schema_conversion import (
    convert_v1_dataset_record,
    convert_v1_draft_record,
)
from src.data.taxonomy import ComparisonType
from src.data.v2_draft_schemas import DatasetRecordDraftV2
from src.data.v2_schemas import DatasetRecordV2


def dataset_payload(text="I study CS", normalized_text=None, slots=None, **overrides):
    normalized_text = text if normalized_text is None else normalized_text
    payload = {
        "id": "v1-record-1",
        "text": text,
        "normalized_text": normalized_text,
        "language": "english",
        "intent": "ask_career_path",
        "slots": [] if slots is None else slots,
        "split": "train",
    }
    payload.update(overrides)
    return payload


def draft_payload(text="I study CS", slots=None, **overrides):
    payload = {
        "text": text,
        "intent": "ask_career_path",
        "language": "english",
        "slots": [] if slots is None else slots,
        "split": "validation",
    }
    payload.update(overrides)
    return payload


def comparison_payload(comparison_type, slots, text):
    return draft_payload(
        text=text,
        intent="compare_paths",
        slots=slots,
        comparison_type=comparison_type,
    )


class SchemaConversionTests(unittest.TestCase):
    def test_dataset_record_copies_safe_fields_and_matching_offsets(self):
        text = "I study CS"
        start = text.index("CS")
        outcome = convert_v1_dataset_record(
            dataset_payload(
                slots=[{
                    "name": "major",
                    "value": "CS",
                    "start": start,
                    "end": start + 2,
                }]
            )
        )

        self.assertEqual(outcome.status, "draft")
        self.assertIsInstance(outcome.draft, DatasetRecordDraftV2)
        self.assertNotIsInstance(outcome.draft, DatasetRecordV2)
        self.assertEqual(outcome.draft.id, "v1-record-1")
        self.assertEqual(outcome.draft.text, text)
        self.assertEqual(outcome.draft.normalized_text, text)
        self.assertEqual(outcome.draft.split.value, "train")
        self.assertEqual(outcome.draft.slots[0].start, start)
        self.assertEqual(outcome.draft.slots[0].end, start + 2)
        self.assertEqual(outcome.draft.slots[0].value, "CS")
        self.assertNotIn("segment_id", outcome.draft.slots[0].model_fields_set)
        self.assertIsNone(outcome.draft.segments)
        self.assertIsNone(outcome.draft.comparisons)
        self.assertIn("slots[0].slot_id", {i.field_path for i in outcome.unresolved_items})
        self.assertIn("slots[0].segment_id", {i.field_path for i in outcome.unresolved_items})

    def test_dataset_normalization_difference_does_not_copy_normalized_offsets(self):
        text = "I  study CS"
        normalized = "I study CS"
        start = normalized.index("CS")
        outcome = convert_v1_dataset_record(
            dataset_payload(
                text=text,
                normalized_text=normalized,
                slots=[{
                    "name": "major",
                    "value": "CS",
                    "start": start,
                    "end": start + 2,
                }],
            )
        )

        self.assertEqual(outcome.status, "draft")
        slot = outcome.draft.slots[0]
        self.assertEqual(slot.value, "CS")
        self.assertNotIn("start", slot.model_fields_set)
        self.assertNotIn("end", slot.model_fields_set)
        unresolved_paths = {item.field_path for item in outcome.unresolved_items}
        self.assertIn("slots[0].start", unresolved_paths)
        self.assertIn("slots[0].end", unresolved_paths)

    def test_normalized_slot_value_absent_from_original_is_not_copied(self):
        text = "\u0623"
        normalized = "\u0627"
        outcome = convert_v1_dataset_record(
            dataset_payload(
                text=text,
                normalized_text=normalized,
                slots=[{"name": "major", "value": normalized, "start": 0, "end": 1}],
            )
        )

        self.assertEqual(outcome.status, "draft")
        slot = outcome.draft.slots[0]
        self.assertNotIn("value", slot.model_fields_set)
        self.assertNotIn("start", slot.model_fields_set)
        self.assertNotIn("end", slot.model_fields_set)
        self.assertIn(
            "slots[0].value",
            {item.field_path for item in outcome.unresolved_items},
        )

    def test_language_mapping_is_conservative(self):
        english = convert_v1_draft_record(draft_payload(language="english"))
        jordanian = convert_v1_draft_record(
            draft_payload(language="jordanian_arabic")
        )

        self.assertEqual(english.draft.language.value, "english")
        self.assertIn("language", english.mapped_fields)
        self.assertNotIn("language", jordanian.draft.model_fields_set)
        self.assertIn(
            "language",
            {item.field_path for item in jordanian.unresolved_items},
        )

    def test_draft_unique_occurrence_gets_original_text_offsets(self):
        outcome = convert_v1_draft_record(
            draft_payload(
                text="I study CS",
                slots=[{"name": "major", "value": "CS"}],
            )
        )

        slot = outcome.draft.slots[0]
        self.assertEqual((slot.start, slot.end), (8, 10))
        self.assertEqual(outcome.draft.text[slot.start:slot.end], slot.value)
        self.assertNotIn("segment_id", slot.model_fields_set)
        self.assertNotIn("slot_id", slot.model_fields_set)

    def test_repeated_draft_slot_occurrences_remain_unresolved(self):
        outcome = convert_v1_draft_record(
            draft_payload(
                text="CS and CS",
                slots=[{"name": "major", "value": "CS"}],
            )
        )

        slot = outcome.draft.slots[0]
        self.assertNotIn("start", slot.model_fields_set)
        self.assertNotIn("end", slot.model_fields_set)
        unresolved_paths = {item.field_path for item in outcome.unresolved_items}
        self.assertIn("slots[0].start", unresolved_paths)
        self.assertIn("slots[0].end", unresolved_paths)

    def test_overlapping_draft_slot_occurrences_remain_unresolved(self):
        outcome = convert_v1_draft_record(
            draft_payload(
                text="New York",
                slots=[
                    {"name": "city", "value": "New York"},
                    {"name": "city", "value": "York"},
                ],
            )
        )

        for slot in outcome.draft.slots:
            self.assertNotIn("start", slot.model_fields_set)
            self.assertNotIn("end", slot.model_fields_set)

    def test_v1_draft_missing_id_and_v2_references_are_unresolved(self):
        outcome = convert_v1_draft_record(
            draft_payload(slots=[{"name": "major", "value": "CS"}])
        )
        paths = {item.field_path for item in outcome.unresolved_items}

        self.assertIsNone(outcome.source_record_id)
        self.assertNotIn("id", outcome.draft.model_fields_set)
        self.assertIn("id", paths)
        self.assertIn("slots[0].slot_id", paths)
        self.assertIn("slots[0].segment_id", paths)
        self.assertIn("comparisons", paths)
        self.assertNotIn("comparisons", outcome.draft.model_fields_set)

    def test_all_six_v1_comparison_types_are_reported_without_v2_participants(self):
        examples = {
            "major_major": (
                [{"name": "major", "value": "Computer Science"}, {"name": "major", "value": "Biology"}],
                "Computer Science vs Biology",
            ),
            "job_job": (
                [{"name": "job_title", "value": "Data Scientist"}, {"name": "job_title", "value": "Accountant"}],
                "Data Scientist vs Accountant",
            ),
            "major_job": (
                [{"name": "major", "value": "Computer Science"}, {"name": "job_title", "value": "Data Scientist"}],
                "Computer Science vs Data Scientist",
            ),
            "industry_industry": (
                [{"name": "industry", "value": "Healthcare"}, {"name": "industry", "value": "Finance"}],
                "Healthcare vs Finance",
            ),
            "industry_job": (
                [{"name": "industry", "value": "Healthcare"}, {"name": "job_title", "value": "Nurse"}],
                "Healthcare vs Nurse",
            ),
            "industry_major": (
                [{"name": "industry", "value": "Healthcare"}, {"name": "major", "value": "Biology"}],
                "Healthcare vs Biology",
            ),
        }

        for raw_comparison_type, (slots, text) in examples.items():
            with self.subTest(comparison_type=raw_comparison_type):
                outcome = convert_v1_draft_record(
                    comparison_payload(raw_comparison_type, slots, text)
                )
                self.assertEqual(outcome.status, "draft")
                self.assertEqual(outcome.comparison_type, ComparisonType(raw_comparison_type))
                self.assertNotIn("comparisons", outcome.draft.model_fields_set)
                self.assertEqual(outcome.draft.comparisons, None)
                self.assertTrue(
                    any(item.field_path == "comparisons" for item in outcome.unresolved_items)
                )

    def test_invalid_dataset_payload_is_quarantined_without_partial_draft(self):
        payload = dataset_payload(
            slots=[{"name": "major", "value": "CS", "start": 0, "end": 2}]
        )
        outcome = convert_v1_dataset_record(payload)

        self.assertEqual(outcome.status, "quarantined")
        self.assertIsNone(outcome.draft)
        self.assertEqual(outcome.source_record_id, "v1-record-1")
        self.assertTrue(outcome.errors)
        self.assertEqual(outcome.errors[0].kind, "validation")

    def test_invalid_draft_payload_is_quarantined_and_keeps_known_comparison_type(self):
        payload = comparison_payload(
            "major_major",
            [{"name": "major", "value": "CS"}, {"name": "major", "value": "IT"}],
            "CS vs IT",
        )
        payload["comparison_type"] = "job_job"
        outcome = convert_v1_draft_record(payload)

        self.assertEqual(outcome.status, "quarantined")
        self.assertIsNone(outcome.draft)
        self.assertEqual(outcome.comparison_type, ComparisonType.JOB_JOB)
        self.assertEqual(outcome.errors[0].kind, "validation")

    def test_invalid_unlocated_v1_draft_slot_is_quarantined(self):
        outcome = convert_v1_draft_record(
            draft_payload(slots=[{"name": "major", "value": "Biology"}])
        )

        self.assertEqual(outcome.status, "quarantined")
        self.assertIsNone(outcome.draft)
        self.assertTrue(outcome.errors)

    def test_dataset_missing_id_is_quarantined_and_hash_is_canonical(self):
        payload = dataset_payload()
        del payload["id"]
        outcome = convert_v1_dataset_record(payload)
        canonical = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")

        self.assertEqual(outcome.status, "quarantined")
        self.assertIsNone(outcome.draft)
        self.assertIsNone(outcome.source_record_id)
        self.assertEqual(outcome.source_payload_sha256, hashlib.sha256(canonical).hexdigest())

    def test_equivalent_mapping_key_orders_have_identical_hashes(self):
        payload = dataset_payload()
        reversed_payload = dict(reversed(list(payload.items())))

        first = convert_v1_dataset_record(payload)
        second = convert_v1_dataset_record(reversed_payload)

        self.assertEqual(first.status, "draft")
        self.assertEqual(second.status, "draft")
        self.assertEqual(first.source_payload_sha256, second.source_payload_sha256)

    def test_unsupported_payload_shape_is_quarantined_without_hash_or_draft(self):
        first_payload = dataset_payload()
        first_payload["unsupported"] = object()
        second_payload = dataset_payload()
        second_payload["unsupported"] = object()

        first = convert_v1_dataset_record(first_payload)
        second = convert_v1_dataset_record(second_payload)

        for outcome in (first, second):
            self.assertEqual(outcome.status, "quarantined")
            self.assertIsNone(outcome.draft)
            self.assertIsNone(outcome.source_payload_sha256)
            self.assertEqual(outcome.errors[0].kind, "conversion")
            self.assertIn("canonical JSON-compatible", outcome.errors[0].message)
            self.assertIn("No source payload hash is available", outcome.errors[0].message)

    def test_converted_draft_does_not_fabricate_final_or_approval_data(self):
        outcome = convert_v1_draft_record(draft_payload())
        draft = outcome.draft

        self.assertEqual(outcome.status, "draft")
        self.assertIsInstance(draft, DatasetRecordDraftV2)
        self.assertNotIsInstance(draft, DatasetRecordV2)
        self.assertNotIn("segments", draft.model_fields_set)
        self.assertNotIn("normalization_version", draft.model_fields_set)
        self.assertNotIn("emotion", draft.model_fields_set)
        self.assertNotIn("dialect", draft.model_fields_set)
        self.assertNotIn("script_style", draft.model_fields_set)
        self.assertNotIn("orthography", draft.model_fields_set)


if __name__ == "__main__":
    unittest.main()
