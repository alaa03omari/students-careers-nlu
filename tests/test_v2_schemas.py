import unittest

from pydantic import ValidationError

from src.api.main import app
from src.data.taxonomy import EmotionType
from src.data.validate_dataset import DatasetRecord, Slot
from src.data.v2_normalization import NORMALIZATION_VERSION, normalize_with_offsets
from src.data.v2_schemas import DatasetRecordV2


def valid_record():
    text = "Compare CS and SE"
    cs_start = text.index("CS")
    se_start = text.index("SE")
    return {
        "schema_version": "2.0",
        "id": "record-1",
        "text": text,
        "normalization_version": NORMALIZATION_VERSION,
        "normalized_text": text,
        "emotion": ["neutral"],
        "dialect": "not_applicable",
        "language": "english",
        "script_style": "latin_script",
        "orthography": "standard_english",
        "segments": [
            {
                "segment_id": "segment-1",
                "start": 0,
                "end": len(text),
                "intent": "compare_paths",
                "dialogue_act": "request",
            }
        ],
        "slots": [
            {
                "slot_id": "slot-1",
                "name": "major",
                "value": "CS",
                "start": cs_start,
                "end": cs_start + len("CS"),
                "segment_id": "segment-1",
            },
            {
                "slot_id": "slot-2",
                "name": "major",
                "value": "SE",
                "start": se_start,
                "end": se_start + len("SE"),
                "segment_id": "segment-1",
            },
        ],
        "comparisons": [
            {
                "comparison_id": "comparison-1",
                "segment_id": "segment-1",
                "operation": "compare",
                "participants": [
                    {
                        "participant_id": "participant-1",
                        "entity_type": "major",
                        "entity_value": "CS",
                        "slot_id": "slot-1",
                    },
                    {
                        "participant_id": "participant-2",
                        "entity_type": "major",
                        "entity_value": "SE",
                        "slot_id": "slot-2",
                    },
                ],
            }
        ],
        "split": "train",
    }


def comparison_record(text, entity_specs):
    raw = valid_record()
    raw["text"] = text
    raw["normalized_text"] = normalize_with_offsets(text).normalized_text
    raw["segments"] = [{
        "segment_id": "segment-1",
        "start": 0,
        "end": len(text),
        "intent": "compare_paths",
        "dialogue_act": "request",
    }]
    raw["slots"] = []
    participants = []
    for index, (entity_type, slot_type, value) in enumerate(entity_specs, 1):
        start = text.index(value)
        slot_id = f"slot-{index}"
        raw["slots"].append({
            "slot_id": slot_id,
            "name": slot_type,
            "value": value,
            "start": start,
            "end": start + len(value),
            "segment_id": "segment-1",
        })
        participants.append({
            "participant_id": f"participant-{index}",
            "entity_type": entity_type,
            "entity_value": value,
            "slot_id": slot_id,
        })
    raw["comparisons"] = [{
        "comparison_id": "comparison-1",
        "segment_id": "segment-1",
        "operation": "compare",
        "participants": participants,
    }]
    return raw


def record_with_slot_spans(text, slot_specs):
    raw = valid_record()
    raw["text"] = text
    raw["normalized_text"] = normalize_with_offsets(text).normalized_text
    raw["segments"] = [{
        "segment_id": "segment-1",
        "start": 0,
        "end": len(text),
        "intent": "no_task",
        "dialogue_act": "statement",
    }]
    raw["slots"] = [
        {
            "slot_id": f"slot-{index}",
            "name": slot_type,
            "value": text[start:end],
            "start": start,
            "end": end,
            "segment_id": "segment-1",
        }
        for index, (start, end, slot_type) in enumerate(slot_specs, 1)
    ]
    raw["comparisons"] = []
    return raw


class V2FinalSchemaTests(unittest.TestCase):
    def test_valid_v2_final_record(self):
        record = DatasetRecordV2.model_validate(valid_record())
        self.assertEqual(record.schema_version, "2.0")
        self.assertEqual(record.segments[0].intent.value, "compare_paths")
        self.assertEqual(record.comparisons[0].participants[1].slot_id, "slot-2")

    def test_schema_version_is_required_and_exact(self):
        raw = valid_record()
        raw.pop("schema_version")
        with self.assertRaises(ValidationError):
            DatasetRecordV2.model_validate(raw)

    def test_normalization_version_must_be_supported(self):
        for version in ("", "   ", "\t\n", "arabic-norm-2026.1"):
            with self.subTest(version=repr(version)):
                raw = valid_record()
                raw["normalization_version"] = version
                with self.assertRaises(ValidationError):
                    DatasetRecordV2.model_validate(raw)

        raw = valid_record()
        raw["schema_version"] = "2.1"
        with self.assertRaises(ValidationError):
            DatasetRecordV2.model_validate(raw)

    def test_final_normalization_and_offsets_are_verified(self):
        raw = record_with_slot_spans("a\u0301 b", [(0, 2, "major")])
        record = DatasetRecordV2.model_validate(raw)
        self.assertEqual(record.normalized_text, "a b")

        invalid = record_with_slot_spans("a\u0301 b", [(0, 1, "major")])
        with self.assertRaisesRegex(ValidationError, "Unmappable"):
            DatasetRecordV2.model_validate(invalid)
        raw["normalized_text"] = raw["text"]
        with self.assertRaisesRegex(ValidationError, "derived text mismatch"):
            DatasetRecordV2.model_validate(raw)
        with self.assertRaisesRegex(ValidationError, "derived text mismatch"):
            DatasetRecordV2.model_validate(record.model_copy(update={"normalized_text": "wrong"}))

    def test_unknown_fields_are_rejected_at_each_level(self):
        raw = valid_record()
        raw["unexpected"] = True
        with self.assertRaises(ValidationError):
            DatasetRecordV2.model_validate(raw)

        raw = valid_record()
        raw["segments"][0]["unexpected"] = True
        with self.assertRaises(ValidationError):
            DatasetRecordV2.model_validate(raw)

        raw = valid_record()
        raw["comparisons"][0]["participants"][0]["unexpected"] = True
        with self.assertRaises(ValidationError):
            DatasetRecordV2.model_validate(raw)

    def test_all_final_annotation_fields_are_required(self):
        for field in (
            "id", "text", "normalization_version", "normalized_text", "emotion",
            "dialect", "language", "script_style", "orthography", "segments",
            "slots", "comparisons", "split",
        ):
            with self.subTest(field=field):
                raw = valid_record()
                raw.pop(field)
                with self.assertRaises(ValidationError):
                    DatasetRecordV2.model_validate(raw)

    def test_nested_models_reject_unknown_taxonomy_values(self):
        raw = valid_record()
        raw["segments"][0]["dialogue_act"] = "invented_act"
        with self.assertRaises(ValidationError):
            DatasetRecordV2.model_validate(raw)

        raw = valid_record()
        raw["slots"][0]["name"] = "invented_slot"
        with self.assertRaises(ValidationError):
            DatasetRecordV2.model_validate(raw)

    def test_segment_and_slot_offsets_are_strict_and_in_range(self):
        raw = valid_record()
        raw["segments"][0]["start"] = True
        with self.assertRaises(ValidationError):
            DatasetRecordV2.model_validate(raw)

        raw = valid_record()
        raw["segments"][0]["end"] = raw["segments"][0]["start"]
        with self.assertRaises(ValidationError):
            DatasetRecordV2.model_validate(raw)

        raw = valid_record()
        raw["segments"][0]["end"] = len(raw["text"]) + 1
        with self.assertRaises(ValidationError):
            DatasetRecordV2.model_validate(raw)

        raw = valid_record()
        raw["slots"][0]["end"] = len(raw["text"]) + 1
        with self.assertRaises(ValidationError):
            DatasetRecordV2.model_validate(raw)

        raw = valid_record()
        raw["slots"][0]["start"] = False
        with self.assertRaises(ValidationError):
            DatasetRecordV2.model_validate(raw)

    def test_segments_must_be_source_ordered_and_non_overlapping(self):
        raw = valid_record()
        raw["segments"] = [
            {
                "segment_id": "segment-a", "start": 0, "end": 8,
                "intent": "ask_salary", "dialogue_act": "question",
            },
            {
                "segment_id": "segment-b", "start": 7, "end": len(raw["text"]),
                "intent": "compare_paths", "dialogue_act": "request",
            },
        ]
        raw["slots"] = []
        raw["comparisons"] = []
        with self.assertRaises(ValidationError):
            DatasetRecordV2.model_validate(raw)

    def test_slot_value_must_match_original_text_and_owner_containment(self):
        raw = valid_record()
        raw["slots"][0]["value"] = "not CS"
        with self.assertRaises(ValidationError):
            DatasetRecordV2.model_validate(raw)

    def test_partial_slot_overlap_is_rejected_even_for_different_types(self):
        raw = record_with_slot_spans(
            "abcdef",
            [(0, 4, "major"), (3, 6, "job_title")],
        )
        with self.assertRaises(ValidationError):
            DatasetRecordV2.model_validate(raw)

    def test_contained_slot_spans_are_rejected(self):
        raw = record_with_slot_spans(
            "abcdef",
            [(0, 6, "major"), (1, 4, "major")],
        )
        with self.assertRaises(ValidationError):
            DatasetRecordV2.model_validate(raw)

    def test_identical_slot_spans_are_rejected_even_for_different_types(self):
        raw = record_with_slot_spans(
            "abcdef",
            [(0, 3, "major"), (0, 3, "job_title")],
        )
        with self.assertRaises(ValidationError):
            DatasetRecordV2.model_validate(raw)

    def test_adjacent_disjoint_and_repeated_value_slots_are_accepted(self):
        raw = record_with_slot_spans(
            "CSCS CS",
            [(0, 2, "major"), (2, 4, "job_title"), (5, 7, "major")],
        )
        record = DatasetRecordV2.model_validate(raw)
        self.assertEqual([slot.value for slot in record.slots], ["CS", "CS", "CS"])

        raw = valid_record()
        raw["segments"][0]["start"] = 9
        with self.assertRaises(ValidationError):
            DatasetRecordV2.model_validate(raw)

    def test_segment_id_is_nullable_but_required(self):
        raw = valid_record()
        raw["comparisons"] = []
        raw["slots"][0]["segment_id"] = None
        record = DatasetRecordV2.model_validate(raw)
        self.assertIsNone(record.slots[0].segment_id)

        raw = valid_record()
        del raw["slots"][0]["segment_id"]
        with self.assertRaises(ValidationError):
            DatasetRecordV2.model_validate(raw)

    def test_ids_are_nonempty_and_unique_within_their_scopes(self):
        raw = valid_record()
        raw["id"] = "   "
        with self.assertRaises(ValidationError):
            DatasetRecordV2.model_validate(raw)

        raw = valid_record()
        raw["segments"][0]["segment_id"] = ""
        with self.assertRaises(ValidationError):
            DatasetRecordV2.model_validate(raw)

        raw = valid_record()
        raw["slots"][1]["slot_id"] = "slot-1"
        with self.assertRaises(ValidationError):
            DatasetRecordV2.model_validate(raw)

        raw = valid_record()
        raw["comparisons"].append({
            **raw["comparisons"][0],
            "participants": [dict(item) for item in raw["comparisons"][0]["participants"]],
        })
        with self.assertRaises(ValidationError):
            DatasetRecordV2.model_validate(raw)

    def test_emotion_is_nonempty_unique_and_exclusive(self):
        for emotions in ([], ["gratitude", "gratitude"], ["neutral", "gratitude"], ["unknown", "neutral"]):
            with self.subTest(emotions=emotions):
                raw = valid_record()
                raw["emotion"] = emotions
                with self.assertRaises(ValidationError):
                    DatasetRecordV2.model_validate(raw)

        raw = valid_record()
        raw["emotion"] = ["gratitude", "satisfaction"]
        self.assertEqual(
            DatasetRecordV2.model_validate(raw).emotion,
            [EmotionType.GRATITUDE, EmotionType.SATISFACTION],
        )

    def test_comparison_structure_and_references_are_validated(self):
        mutations = []

        raw = valid_record()
        raw["comparisons"][0]["participants"] = raw["comparisons"][0]["participants"][:1]
        mutations.append(raw)

        raw = valid_record()
        raw["comparisons"][0]["participants"][1]["participant_id"] = "participant-1"
        mutations.append(raw)

        raw = valid_record()
        raw["comparisons"][0]["segment_id"] = "missing-segment"
        mutations.append(raw)

        raw = valid_record()
        second_comparison = {
            **raw["comparisons"][0],
            "segment_id": "segment-1",
            "participants": [dict(participant) for participant in raw["comparisons"][0]["participants"]],
        }
        raw["comparisons"].append(second_comparison)
        mutations.append(raw)

        raw = valid_record()
        raw["segments"][0]["intent"] = "ask_salary"
        mutations.append(raw)

        raw = valid_record()
        raw["comparisons"][0]["participants"][0]["slot_id"] = "missing-slot"
        mutations.append(raw)

        raw = valid_record()
        raw["comparisons"][0]["participants"][0]["entity_value"] = "other"
        mutations.append(raw)

        raw = valid_record()
        raw["comparisons"][0]["participants"][0]["entity_type"] = "job"
        mutations.append(raw)

        raw = valid_record()
        raw["comparisons"][0]["participants"].reverse()
        mutations.append(raw)

        raw = valid_record()
        raw["slots"][0]["segment_id"] = None
        mutations.append(raw)

        raw = valid_record()
        raw["slots"][0]["segment_id"] = "missing-segment"
        mutations.append(raw)

        for index, invalid in enumerate(mutations):
            with self.subTest(case=index):
                with self.assertRaises(ValidationError):
                    DatasetRecordV2.model_validate(invalid)

    def test_comparison_supports_three_participants_in_mention_order(self):
        raw = valid_record()
        text = "Compare CS and SE and CE"
        raw["text"] = text
        raw["normalized_text"] = normalize_with_offsets(text).normalized_text
        raw["segments"][0]["end"] = len(text)
        values = ["CS", "SE", "CE"]
        raw["slots"] = []
        participants = []
        for index, value in enumerate(values, 1):
            start = text.index(value)
            slot_id = f"slot-{index}"
            raw["slots"].append({
                "slot_id": slot_id, "name": "major", "value": value,
                "start": start, "end": start + len(value), "segment_id": "segment-1",
            })
            participants.append({
                "participant_id": f"participant-{index}", "entity_type": "major",
                "entity_value": value, "slot_id": slot_id,
            })
        raw["comparisons"][0]["participants"] = participants
        self.assertEqual(len(DatasetRecordV2.model_validate(raw).comparisons[0].participants), 3)

    def test_valid_mixed_type_comparison(self):
        raw = comparison_record(
            "قارن علوم الحاسوب مع مهندس برمجيات وقطاع التقنية",
            [
                ("major", "major", "علوم الحاسوب"),
                ("job", "job_title", "مهندس برمجيات"),
                ("industry", "industry", "قطاع التقنية"),
            ],
        )
        record = DatasetRecordV2.model_validate(raw)
        self.assertEqual(
            [participant.entity_type.value for participant in record.comparisons[0].participants],
            ["major", "job", "industry"],
        )

    def test_job_participant_references_job_title_slot(self):
        raw = comparison_record(
            "قارن علوم الحاسوب مع مهندس برمجيات",
            [
                ("major", "major", "علوم الحاسوب"),
                ("job", "job_title", "مهندس برمجيات"),
            ],
        )
        record = DatasetRecordV2.model_validate(raw)
        self.assertEqual(record.slots[1].name.value, "job_title")
        self.assertEqual(record.comparisons[0].participants[1].entity_type.value, "job")

    def test_industry_participant_references_industry_slot(self):
        raw = comparison_record(
            "قارن علوم الحاسوب مع قطاع التقنية",
            [
                ("major", "major", "علوم الحاسوب"),
                ("industry", "industry", "قطاع التقنية"),
            ],
        )
        record = DatasetRecordV2.model_validate(raw)
        self.assertEqual(record.slots[1].name.value, "industry")
        self.assertEqual(record.comparisons[0].participants[1].entity_type.value, "industry")

    def test_tied_participant_start_offsets_are_rejected(self):
        raw = comparison_record(
            "قارن علوم الحاسوب",
            [
                ("major", "major", "علوم الحاسوب"),
                ("job", "job_title", "علوم"),
            ],
        )
        with self.assertRaises(ValidationError):
            DatasetRecordV2.model_validate(raw)

    def test_arabic_emoji_offsets_use_python_code_points(self):
        text = "مرحبا 😀 أدرس هندسة البرمجيات"
        segment_start = text.index("أدرس")
        slot_value = "هندسة البرمجيات"
        slot_start = text.index(slot_value)
        raw = valid_record()
        raw["text"] = text
        raw["normalized_text"] = normalize_with_offsets(text).normalized_text
        raw["language"] = "arabic"
        raw["dialect"] = "jordanian"
        raw["script_style"] = "arabic_script"
        raw["orthography"] = "informal_arabic"
        raw["segments"] = [{
            "segment_id": "segment-1",
            "start": segment_start,
            "end": len(text),
            "intent": "no_task",
            "dialogue_act": "statement",
        }]
        raw["slots"] = [{
            "slot_id": "slot-1",
            "name": "major",
            "value": slot_value,
            "start": slot_start,
            "end": slot_start + len(slot_value),
            "segment_id": "segment-1",
        }]
        raw["comparisons"] = []

        record = DatasetRecordV2.model_validate(raw)
        self.assertEqual(record.segments[0].start, segment_start)
        self.assertEqual(record.segments[0].end, len(text))
        self.assertEqual(record.slots[0].start, slot_start)
        self.assertEqual(record.slots[0].end, slot_start + len(slot_value))
        self.assertEqual(text[record.slots[0].start:record.slots[0].end], slot_value)

        utf16_start = len(text[:slot_start].encode("utf-16-le")) // 2
        self.assertEqual(utf16_start, slot_start + 1)
        utf16_record = valid_record()
        utf16_record["text"] = text
        utf16_record["normalized_text"] = text
        utf16_record["segments"] = raw["segments"]
        utf16_record["slots"] = [dict(raw["slots"][0])]
        utf16_record["comparisons"] = []
        utf16_record["slots"][0]["start"] = utf16_start
        utf16_record["slots"][0]["end"] = utf16_start + len(slot_value)
        with self.assertRaises(ValidationError):
            DatasetRecordV2.model_validate(utf16_record)

        out_of_bounds = valid_record()
        out_of_bounds["text"] = text
        out_of_bounds["normalized_text"] = text
        out_of_bounds["segments"] = [{
            **raw["segments"][0],
            "end": len(text) + 1,
        }]
        out_of_bounds["slots"] = []
        out_of_bounds["comparisons"] = []
        with self.assertRaises(ValidationError):
            DatasetRecordV2.model_validate(out_of_bounds)

    def test_existing_v1_imports_and_openapi_names_are_unchanged(self):
        self.assertEqual(
            set(DatasetRecord.model_fields),
            {"id", "text", "normalized_text", "language", "intent", "slots", "split"},
        )
        self.assertEqual(set(Slot.model_fields), {"name", "value", "start", "end"})
        self.assertIn("DatasetRecord", DatasetRecord.model_json_schema()["title"])

        schemas = app.openapi()["components"]["schemas"]
        self.assertIn("PredictionResponse", schemas)
        self.assertIn("IntentType", schemas)
        self.assertIn("SlotType", schemas)
        self.assertNotIn("IntentTypeV2", schemas)
        self.assertEqual(
            schemas["IntentType"]["enum"],
            [
                "compare_paths", "ask_admission_score", "ask_salary", "ask_university_info",
                "ask_tuition_fees", "ask_scholarship", "ask_job_requirements",
                "ask_career_path", "ask_university_location", "ask_major_courses",
                "ask_job_opportunities", "out_of_scope",
            ],
        )


if __name__ == "__main__":
    unittest.main()
