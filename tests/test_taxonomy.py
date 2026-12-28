import unittest

from src.api.main import app
from src.api.inference import slot_checkpoint_labels
from src.api.qwen import QwenRawPrediction
from src.api.schemas import PredictionResponse
from src.data.generation.config import INTENTS, SLOTS
from src.evaluation.compare_intents import checkpoint_labels
from src.models.arabert_data import INTENT_LABELS as TRAIN_INTENT_LABELS
from src.models.arabert_data import SLOT_LABELS as TRAIN_SLOT_LABELS
from src.data.taxonomy import (
    COMPARISON_ENTITY_TO_SLOT_TYPE_V2,
    ComparisonEntityType,
    ComparisonOperation,
    ComparisonType,
    DialogueActType,
    DialectType,
    EmotionType,
    IntentType,
    IntentTypeV2,
    LanguageType,
    LanguageTypeV2,
    OrthographyType,
    ScriptStyleType,
    SlotType,
    SlotTypeV2,
    SplitType,
    SplitTypeV2,
    V1_INTENT_LABELS,
    V1_SLOT_LABELS,
)
from src.data.validate_dataset import (
    DatasetRecord,
    IntentType as DatasetIntentType,
    LanguageType as DatasetLanguageType,
    SlotType as DatasetSlotType,
    SplitType as DatasetSplitType,
)
from src.data.validate_drafts import (
    ComparisonType as DraftComparisonType,
    DraftRecord,
    IntentType as DraftIntentType,
    LanguageType as DraftLanguageType,
    SlotType as DraftSlotType,
    SplitType as DraftSplitType,
)


class CanonicalTaxonomyTests(unittest.TestCase):
    def test_v1_enum_values_and_order_are_frozen(self):
        self.assertEqual(
            [value.value for value in IntentType],
            [
                "compare_paths", "ask_admission_score", "ask_salary",
                "ask_university_info", "ask_tuition_fees", "ask_scholarship",
                "ask_job_requirements", "ask_career_path",
                "ask_university_location", "ask_major_courses",
                "ask_job_opportunities", "out_of_scope",
            ],
        )
        self.assertEqual(
            [value.value for value in SlotType],
            [
                "major", "university", "city", "job_title", "degree_level",
                "admission_year", "country", "industry",
            ],
        )
        self.assertEqual([value.value for value in SplitType], ["train", "validation", "test"])
        self.assertEqual(
            [value.value for value in LanguageType],
            ["jordanian_arabic", "formal_arabic", "code_switching", "arabizi", "english"],
        )
        self.assertEqual(
            [value.value for value in ComparisonType],
            [
                "major_major", "job_job", "major_job", "industry_industry",
                "industry_job", "industry_major",
            ],
        )

    def test_v1_label_order_constants_match_enum_definitions(self):
        self.assertEqual(V1_INTENT_LABELS, tuple(value.value for value in IntentType))
        expected_slots = ("O",) + tuple(
            f"{prefix}-{slot.value}"
            for slot in SlotType
            for prefix in ("B", "I")
        )
        self.assertEqual(V1_SLOT_LABELS, expected_slots)
        self.assertEqual(len(V1_INTENT_LABELS), 12)
        self.assertEqual(len(V1_SLOT_LABELS), 17)

    def test_v2_only_no_task_is_not_in_v1(self):
        self.assertEqual(IntentTypeV2.NO_TASK.value, "no_task")
        self.assertNotIn("no_task", {value.value for value in IntentType})
        self.assertEqual(len(IntentTypeV2), 13)

    def test_v1_and_v2_types_are_distinct(self):
        self.assertIsNot(LanguageType, LanguageTypeV2)
        self.assertIsNot(ComparisonType, ComparisonOperation)
        self.assertEqual([value.value for value in LanguageTypeV2],
                         ["arabic", "english", "mixed", "other", "unknown"])

    def test_v2_taxonomies_match_approved_values(self):
        self.assertEqual(
            [value.value for value in IntentTypeV2],
            [value.value for value in IntentType] + ["no_task"],
        )
        self.assertEqual([value.value for value in SlotTypeV2], [value.value for value in SlotType])
        self.assertEqual([value.value for value in SplitTypeV2], [value.value for value in SplitType])
        self.assertEqual(
            [value.value for value in DialogueActType],
            ["question", "request", "greeting", "thanks", "apology", "confirmation",
             "correction", "disagreement", "acknowledgment", "clarification_request",
             "complaint", "farewell", "statement", "other", "unknown"],
        )
        self.assertEqual(
            [value.value for value in EmotionType],
            ["neutral", "confusion", "frustration", "anger", "satisfaction", "gratitude",
             "sadness", "excitement", "anxiety", "other", "unknown"],
        )
        self.assertEqual(
            [value.value for value in DialectType],
            ["jordanian", "palestinian", "syrian", "lebanese", "egyptian", "saudi",
             "emirati", "kuwaiti", "qatari", "bahraini", "omani", "iraqi", "yemeni",
             "sudanese", "maghrebi", "msa", "mixed_dialect", "other", "unknown",
             "not_applicable"],
        )
        self.assertEqual(
            [value.value for value in ScriptStyleType],
            ["arabic_script", "latin_script", "mixed_arabic_latin", "other", "unknown"],
        )
        self.assertEqual(
            [value.value for value in OrthographyType],
            ["standard_arabic", "informal_arabic", "arabizi", "standard_english",
             "mixed", "other", "unknown"],
        )
        self.assertEqual([value.value for value in ComparisonOperation], ["compare"])
        self.assertEqual(
            [value.value for value in ComparisonEntityType], ["major", "job", "industry"]
        )

    def test_v2_comparison_entity_to_slot_mapping(self):
        self.assertEqual(
            COMPARISON_ENTITY_TO_SLOT_TYPE_V2,
            {
                ComparisonEntityType.MAJOR: SlotTypeV2.MAJOR,
                ComparisonEntityType.JOB: SlotTypeV2.JOB_TITLE,
                ComparisonEntityType.INDUSTRY: SlotTypeV2.INDUSTRY,
            },
        )
        with self.assertRaises(TypeError):
            COMPARISON_ENTITY_TO_SLOT_TYPE_V2[ComparisonEntityType.MAJOR] = SlotTypeV2.CITY

    def test_legacy_module_imports_reexport_canonical_v1_types(self):
        self.assertIs(DatasetIntentType, IntentType)
        self.assertIs(DraftIntentType, IntentType)
        self.assertIs(DatasetSlotType, SlotType)
        self.assertIs(DraftSlotType, SlotType)
        self.assertIs(DatasetSplitType, SplitType)
        self.assertIs(DraftSplitType, SplitType)
        self.assertIs(DatasetLanguageType, LanguageType)
        self.assertIs(DraftLanguageType, LanguageType)
        self.assertIs(DraftComparisonType, ComparisonType)

    def test_generation_lists_keep_list_type_values_and_order(self):
        self.assertIsInstance(INTENTS, list)
        self.assertIsInstance(SLOTS, list)
        self.assertEqual(INTENTS, list(V1_INTENT_LABELS))
        self.assertEqual(
            SLOTS,
            ["major", "university", "city", "job_title", "degree_level",
             "admission_year", "country", "industry"],
        )

    def test_pydantic_and_openapi_v1_schema_names_are_preserved(self):
        dataset_defs = DatasetRecord.model_json_schema()["$defs"]
        self.assertTrue({"IntentType", "SlotType", "SplitType", "LanguageType"}.issubset(dataset_defs))
        draft_defs = DraftRecord.model_json_schema()["$defs"]
        self.assertTrue(
            {"IntentType", "SlotType", "SplitType", "LanguageType", "ComparisonType"}
            .issubset(draft_defs)
        )
        prediction_defs = PredictionResponse.model_json_schema()["$defs"]
        self.assertTrue({"IntentType", "SlotType"}.issubset(prediction_defs))
        qwen_defs = QwenRawPrediction.model_json_schema()["$defs"]
        self.assertTrue({"IntentType", "SlotType"}.issubset(qwen_defs))

        openapi_schemas = app.openapi()["components"]["schemas"]
        self.assertIn("PredictionResponse", openapi_schemas)
        self.assertIn("IntentType", openapi_schemas)
        self.assertIn("SlotType", openapi_schemas)
        self.assertEqual(openapi_schemas["IntentType"]["enum"], list(V1_INTENT_LABELS))
        self.assertEqual(
            openapi_schemas["SlotType"]["enum"],
            [
                "major", "university", "city", "job_title", "degree_level",
                "admission_year", "country", "industry",
            ],
        )

    def test_effective_arabert_checkpoint_mappings_match_v1_label_orders(self):
        # The training path imports these lists and enumerates them into
        # id2label/label2id when constructing each model checkpoint.
        self.assertEqual(tuple(TRAIN_INTENT_LABELS), V1_INTENT_LABELS)
        self.assertEqual(tuple(TRAIN_SLOT_LABELS), V1_SLOT_LABELS)

        intent_config = {
            "id2label": {index: label for index, label in enumerate(TRAIN_INTENT_LABELS)},
            "label2id": {label: index for index, label in enumerate(TRAIN_INTENT_LABELS)},
        }
        slot_config = {
            "id2label": {index: label for index, label in enumerate(TRAIN_SLOT_LABELS)},
            "label2id": {label: index for index, label in enumerate(TRAIN_SLOT_LABELS)},
        }
        intent_mapping = checkpoint_labels(intent_config)
        slot_mapping = slot_checkpoint_labels(slot_config)
        self.assertEqual(
            tuple(intent_mapping[index] for index in range(len(intent_mapping))),
            V1_INTENT_LABELS,
        )
        self.assertEqual(
            tuple(slot_mapping[index] for index in range(len(slot_mapping))),
            V1_SLOT_LABELS,
        )


if __name__ == "__main__":
    unittest.main()
