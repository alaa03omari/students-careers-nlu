import unittest

from pydantic import ValidationError

from src.data.v2_draft_schemas import DatasetRecordDraftV2
from src.data.v2_normalization import NORMALIZATION_VERSION
from src.data.v2_schemas import DatasetRecordV2


def complete_draft():
    text = "I study CS"
    return {
        "schema_version": "2.0",
        "id": "draft-1",
        "text": text,
        "normalization_version": NORMALIZATION_VERSION,
        "normalized_text": text,
        "emotion": ["neutral"],
        "dialect": "not_applicable",
        "language": "english",
        "script_style": "latin_script",
        "orthography": "standard_english",
        "segments": [{
            "segment_id": "segment-1",
            "start": 0,
            "end": len(text),
            "intent": "no_task",
            "dialogue_act": "statement",
        }],
        "slots": [],
        "comparisons": [],
        "split": "train",
    }


class V2DraftSchemaTests(unittest.TestCase):
    def test_schema_version_is_required_and_exact(self):
        raw = complete_draft()
        raw.pop("schema_version")
        with self.assertRaises(ValidationError):
            DatasetRecordDraftV2.model_validate(raw)

        raw = complete_draft()
        raw["segments"][0]["intent"] = "compare_paths"
        raw["schema_version"] = "2.1"
        with self.assertRaises(ValidationError):
            DatasetRecordDraftV2.model_validate(raw)

    def test_valid_complete_draft(self):
        draft = DatasetRecordDraftV2.model_validate(complete_draft())
        self.assertEqual(draft.schema_version, "2.0")
        self.assertEqual(draft.unresolved_items, [])

    def test_valid_incomplete_draft_requires_unresolved_items(self):
        raw = complete_draft()
        del raw["emotion"]
        raw["unresolved_items"] = [{
            "field_path": "emotion",
            "reason": "Message emotion has not been reviewed yet.",
        }]

        draft = DatasetRecordDraftV2.model_validate(raw)
        self.assertIsNone(draft.emotion)
        self.assertNotIn("emotion", draft.model_fields_set)
        self.assertEqual(draft.unresolved_items[0].field_path, "emotion")
        self.assertNotIn("emotion", draft.model_dump(exclude_unset=True))

    def test_uncovered_missing_fields_are_rejected(self):
        raw = complete_draft()
        del raw["dialect"]
        with self.assertRaises(ValidationError):
            DatasetRecordDraftV2.model_validate(raw)

    def test_unresolved_parent_does_not_cover_missing_sibling(self):
        raw = complete_draft()
        del raw["emotion"]
        del raw["dialect"]
        raw["unresolved_items"] = [
            {"field_path": "emotion", "reason": "Needs review"}
        ]

        with self.assertRaises(ValueError):
            DatasetRecordDraftV2.model_validate(raw)

    def test_unknown_fields_are_rejected(self):
        raw = complete_draft()
        raw["draft_status"] = "pending"
        with self.assertRaises(ValidationError):
            DatasetRecordDraftV2.model_validate(raw)

    def test_explicit_null_is_not_a_missing_annotation_marker(self):
        raw = complete_draft()
        raw["emotion"] = None
        raw["unresolved_items"] = [{"field_path": "emotion", "reason": "Not annotated."}]
        with self.assertRaises(ValidationError):
            DatasetRecordDraftV2.model_validate(raw)

    def test_explicit_null_segment_owner_is_semantic_and_distinct_from_missing(self):
        raw = complete_draft()
        text = raw["text"]
        start = text.index("CS")
        raw["slots"] = [{
            "slot_id": "slot-1",
            "name": "major",
            "value": "CS",
            "start": start,
            "end": start + 2,
            "segment_id": None,
        }]
        draft = DatasetRecordDraftV2.model_validate(raw)
        self.assertIsNone(draft.slots[0].segment_id)
        self.assertIn("segment_id", draft.slots[0].model_fields_set)

        raw["slots"][0].pop("segment_id")
        raw["unresolved_items"] = [{
            "field_path": "slots[0].segment_id",
            "reason": "Semantic ownership has not been decided.",
        }]
        draft = DatasetRecordDraftV2.model_validate(raw)
        self.assertIsNone(draft.slots[0].segment_id)
        self.assertNotIn("segment_id", draft.slots[0].model_fields_set)

    def test_root_serialization_preserves_explicit_null_but_omits_missing(self):
        raw = complete_draft()
        raw["text"] = "I study CS SE"
        raw["normalized_text"] = raw["text"]
        raw["segments"][0]["end"] = len(raw["text"])
        raw["slots"] = [
            {
                "slot_id": "slot-explicit",
                "name": "major",
                "value": "CS",
                "start": 8,
                "end": 10,
                "segment_id": None,
            },
            {
                "slot_id": "slot-missing",
                "name": "job_title",
                "value": "SE",
                "start": 11,
                "end": 13,
            },
        ]
        raw["unresolved_items"] = [
            {
                "field_path": "slots[1].segment_id",
                "reason": "Ownership needs review",
            }
        ]

        draft = DatasetRecordDraftV2.model_validate(raw)
        serialized = draft.model_dump(exclude_unset=True)

        self.assertIn("segment_id", serialized["slots"][0])
        self.assertIsNone(serialized["slots"][0]["segment_id"])
        self.assertNotIn("segment_id", serialized["slots"][1])

    def test_unknown_comparison_slot_reference_requires_its_own_unresolved_item(self):
        raw = complete_draft()
        raw["segments"][0]["intent"] = "compare_paths"
        raw["comparisons"] = [
            {
                "comparison_id": "comparison-1",
                "segment_id": "segment-1",
                "operation": "compare",
                "participants": [
                    {
                        "participant_id": "participant-1",
                        "entity_type": "major",
                        "entity_value": "CS",
                        "slot_id": "missing-slot",
                    },
                    {
                        "participant_id": "participant-2",
                        "entity_type": "major",
                        "entity_value": "IT",
                        "slot_id": "another-missing-slot",
                    },
                ],
            }
        ]

        raw["unresolved_items"] = [
            {"field_path": "emotion", "reason": "Needs review"}
        ]
        with self.assertRaises(ValueError):
            DatasetRecordDraftV2.model_validate(raw)

        raw["unresolved_items"] = [
            {
                "field_path": "comparisons[0].participants[0].slot_id",
                "reason": "Slot reference needs review",
            },
            {
                "field_path": "comparisons[0].participants[1].slot_id",
                "reason": "Slot reference needs review",
            },
        ]
        draft = DatasetRecordDraftV2.model_validate(raw)
        self.assertEqual(len(draft.comparisons), 1)

    def test_unknown_taxonomy_values_are_rejected(self):
        raw = complete_draft()
        raw["unresolved_items"] = [{"field_path": "segments[0].intent", "reason": "Review intent."}]
        raw["segments"][0]["intent"] = "invented_intent"
        with self.assertRaises(ValidationError):
            DatasetRecordDraftV2.model_validate(raw)

        raw = complete_draft()
        raw["unresolved_items"] = [{"field_path": "language", "reason": "Review language."}]
        raw["language"] = "invented_language"
        with self.assertRaises(ValidationError):
            DatasetRecordDraftV2.model_validate(raw)

    def test_unresolved_item_structure_is_strict_and_paths_are_not_allowlisted(self):
        raw = complete_draft()
        del raw["emotion"]
        raw["unresolved_items"] = [{"field_path": "emotion"}]
        with self.assertRaises(ValidationError):
            DatasetRecordDraftV2.model_validate(raw)

        raw["unresolved_items"] = [{
            "field_path": "emotion",
            "reason": "Not reviewed.",
            "unexpected": True,
        }]
        with self.assertRaises(ValidationError):
            DatasetRecordDraftV2.model_validate(raw)

        raw["unresolved_items"] = [{
            "field_path": "future.annotation.path",
            "reason": "A future annotation needs review.",
        }]
        with self.assertRaises(ValidationError):
            DatasetRecordDraftV2.model_validate(raw)

        raw["unresolved_items"] = [
            {"field_path": "emotion", "reason": "Not reviewed."},
            {"field_path": "future.annotation.path", "reason": "Open field path."},
        ]
        draft = DatasetRecordDraftV2.model_validate(raw)
        self.assertEqual(len(draft.unresolved_items), 2)

    def test_populated_ids_remain_unique_in_incomplete_drafts(self):
        raw = complete_draft()
        raw["segments"].append(dict(raw["segments"][0]))
        raw["unresolved_items"] = [{
            "field_path": "emotion",
            "reason": "Emotion has not been reviewed.",
        }]
        del raw["emotion"]
        with self.assertRaises(ValidationError):
            DatasetRecordDraftV2.model_validate(raw)

    def test_draft_only_field_and_incomplete_draft_are_rejected_by_final_schema(self):
        complete = DatasetRecordDraftV2.model_validate(complete_draft())
        with self.assertRaises(ValidationError):
            DatasetRecordV2.model_validate(complete.model_dump())

        raw = complete_draft()
        del raw["emotion"]
        raw["unresolved_items"] = [{"field_path": "emotion", "reason": "Not reviewed."}]
        incomplete = DatasetRecordDraftV2.model_validate(raw)
        with self.assertRaises(ValidationError):
            DatasetRecordV2.model_validate(incomplete.model_dump())

    def test_missing_ids_and_offsets_are_not_fabricated(self):
        raw = complete_draft()
        del raw["id"]
        del raw["segments"][0]["segment_id"]
        del raw["segments"][0]["start"]
        del raw["segments"][0]["end"]
        raw["slots"] = [{"name": "major", "value": "CS"}]
        raw["unresolved_items"] = [
            {"field_path": "id", "reason": "Record ID not assigned."},
            {"field_path": "segments[0]", "reason": "Segment ID and offsets not established."},
            {"field_path": "slots[0]", "reason": "Slot ID and offsets not established."},
        ]

        draft = DatasetRecordDraftV2.model_validate(raw)
        segment = draft.segments[0]
        slot = draft.slots[0]
        self.assertIsNone(draft.id)
        self.assertIsNone(segment.segment_id)
        self.assertIsNone(segment.start)
        self.assertIsNone(segment.end)
        self.assertIsNone(slot.slot_id)
        self.assertIsNone(slot.start)
        self.assertIsNone(slot.end)
        self.assertNotIn("id", draft.model_dump(exclude_unset=True))
        self.assertNotIn("segment_id", segment.model_dump(exclude_unset=True))
        self.assertNotIn("start", segment.model_dump(exclude_unset=True))
        self.assertNotIn("slot_id", slot.model_dump(exclude_unset=True))

    def test_original_text_spans_are_checked_when_evidence_is_present(self):
        raw = complete_draft()
        start = raw["text"].index("CS")
        raw["slots"] = [{
            "slot_id": "slot-1",
            "name": "major",
            "value": "not CS",
            "start": start,
            "end": start + 2,
            "segment_id": None,
        }]
        with self.assertRaises(ValidationError):
            DatasetRecordDraftV2.model_validate(raw)

    def test_known_overlapping_slots_are_rejected_despite_unrelated_unresolved_field(self):
        raw = complete_draft()
        text = "abcdef"
        raw["text"] = text
        raw["normalized_text"] = text
        raw["segments"] = [{
            "segment_id": "segment-1",
            "start": 0,
            "end": len(text),
            "intent": "no_task",
            "dialogue_act": "statement",
        }]
        raw["slots"] = [
            {
                "slot_id": "slot-1",
                "name": "major",
                "value": "abcd",
                "start": 0,
                "end": 4,
                "segment_id": None,
            },
            {
                "slot_id": "slot-2",
                "name": "job_title",
                "value": "def",
                "start": 3,
                "end": 6,
                "segment_id": None,
            },
        ]
        del raw["emotion"]
        raw["unresolved_items"] = [{
            "field_path": "emotion",
            "reason": "Emotion has not been reviewed.",
        }]

        with self.assertRaises(ValidationError):
            DatasetRecordDraftV2.model_validate(raw)

    def test_adjacent_and_repeated_value_slots_are_accepted_in_draft(self):
        raw = complete_draft()
        text = "CSCS CS"
        raw["text"] = text
        raw["normalized_text"] = text
        raw["segments"] = [{
            "segment_id": "segment-1",
            "start": 0,
            "end": len(text),
            "intent": "no_task",
            "dialogue_act": "statement",
        }]
        raw["slots"] = [
            {
                "slot_id": "slot-1",
                "name": "major",
                "value": "CS",
                "start": 0,
                "end": 2,
                "segment_id": None,
            },
            {
                "slot_id": "slot-2",
                "name": "job_title",
                "value": "CS",
                "start": 2,
                "end": 4,
                "segment_id": None,
            },
            {
                "slot_id": "slot-3",
                "name": "major",
                "value": "CS",
                "start": 5,
                "end": 7,
                "segment_id": None,
            },
        ]

        draft = DatasetRecordDraftV2.model_validate(raw)
        self.assertEqual([slot.value for slot in draft.slots], ["CS", "CS", "CS"])

    def test_incomplete_slot_span_is_not_assumed_to_overlap(self):
        raw = complete_draft()
        raw["text"] = "abcdef"
        raw["normalized_text"] = raw["text"]
        raw["segments"] = [{
            "segment_id": "segment-1",
            "start": 0,
            "end": 6,
            "intent": "no_task",
            "dialogue_act": "statement",
        }]
        raw["slots"] = [
            {
                "slot_id": "slot-partial",
                "name": "major",
                "value": "ab",
                "start": 0,
                "segment_id": None,
            },
            {
                "slot_id": "slot-known",
                "name": "job_title",
                "value": "cd",
                "start": 2,
                "end": 4,
                "segment_id": None,
            },
        ]
        raw["unresolved_items"] = [{
            "field_path": "slots[0].end",
            "reason": "The end offset has not been established.",
        }]

        draft = DatasetRecordDraftV2.model_validate(raw)
        self.assertNotIn("end", draft.slots[0].model_dump(exclude_unset=True))
        self.assertEqual(draft.slots[1].start, 2)

    def test_partial_span_with_proven_overlap_is_rejected(self):
        raw = complete_draft()
        raw["text"] = "abcdef"
        raw["normalized_text"] = raw["text"]
        raw["segments"] = [{
            "segment_id": "segment-1",
            "start": 0,
            "end": 6,
            "intent": "no_task",
            "dialogue_act": "statement",
        }]
        raw["slots"] = [
            {
                "slot_id": "slot-partial",
                "name": "major",
                "value": "c",
                "start": 2,
                "segment_id": None,
            },
            {
                "slot_id": "slot-known",
                "name": "job_title",
                "value": "bcd",
                "start": 1,
                "end": 4,
                "segment_id": None,
            },
        ]
        raw["unresolved_items"] = [{
            "field_path": "slots[0].end",
            "reason": "The end offset has not been established.",
        }]

        with self.assertRaises(ValidationError):
            DatasetRecordDraftV2.model_validate(raw)

        raw = complete_draft()
        raw["segments"][0]["end"] = len(raw["text"]) + 1
        with self.assertRaises(ValidationError):
            DatasetRecordDraftV2.model_validate(raw)

    def test_boolean_offsets_are_rejected_even_in_drafts(self):
        raw = complete_draft()
        raw["segments"][0]["start"] = True
        with self.assertRaises(ValidationError):
            DatasetRecordDraftV2.model_validate(raw)

if __name__ == "__main__":
    unittest.main()
