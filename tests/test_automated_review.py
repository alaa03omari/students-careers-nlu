import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import Mock, patch

from pydantic import ValidationError

from src.data.review.automated_review import (
    BENCHMARK_RECORD_COUNT,
    _compare_semantic_assessment,
    _deterministic_findings,
    request_semantic_assessment,
    run_benchmark,
    select_benchmark_records,
)
from src.data.review.automated_review_schema import (
    AutomatedReviewResult,
    DeterministicFindings,
    DisagreementFlags,
    EntityPrediction,
    IndependentSemanticAssessment,
    ReviewRecommendation,
)


def semantic_assessment(
    intent="ask_salary",
    language="english",
    entities=None,
):
    return IndependentSemanticAssessment(
        likely_intent=intent,
        likely_language=language,
        likely_entities=entities or [],
        likely_comparison_type=None,
        linguistic_quality="natural",
        issues=[],
        confidence=0.95,
    )


def draft_record(
    line_number,
    intent="ask_salary",
    language="english",
    text=None,
):
    return (
        line_number,
        json.dumps(
            {
                "text": text or f"unique text {line_number}",
                "intent": intent,
                "language": language,
                "slots": [],
                "split": "train",
            }
        ) + "\n",
        {
            "text": text or f"unique text {line_number}",
            "intent": intent,
            "language": language,
            "slots": [],
            "split": "train",
        },
    )


class AutomatedReviewSchemaTests(unittest.TestCase):
    def test_valid_result_schema(self):
        result = AutomatedReviewResult(
            record_id="draft_line_1",
            source_file="drafts.jsonl",
            source_line=1,
            source_sha256="0" * 64,
            model_name="gemma4:e2b",
            reviewed_at=datetime.now(timezone.utc),
            deterministic_findings=DeterministicFindings(
                schema_valid=True,
                quality_errors=[],
                exact_slot_substrings_valid=True,
                normalization_valid=True,
                offsets_valid=True,
                comparison_type_valid=True,
                duplicate_message=False,
                duplicate_with=[],
                near_duplicate_candidates=[],
                existing_intent="ask_salary",
                existing_language="english",
                existing_slots=[],
                existing_comparison_type=None,
            ),
            semantic_findings=semantic_assessment(),
            disagreements=DisagreementFlags(),
            confidence=0.95,
            recommendation=ReviewRecommendation.MACHINE_REVIEW_PASS,
            retry_count=0,
            latency_seconds=1.0,
            json_valid=True,
        )

        self.assertEqual(result.record_id, "draft_line_1")

    def test_malformed_semantic_output_is_rejected(self):
        with self.assertRaises(ValidationError):
            IndependentSemanticAssessment.model_validate(
                {
                    "likely_intent": "ask_salary",
                    "likely_language": "english",
                    "likely_entities": [],
                    "linguistic_quality": "natural",
                    "issues": [],
                    "confidence": 2.0,
                }
            )

    def test_json_schema_contains_project_specific_descriptions(self):
        schema = IndependentSemanticAssessment.model_json_schema()
        properties = schema["properties"]

        self.assertIn(
            "jordanian_arabic",
            properties["likely_language"]["description"],
        )
        self.assertIn(
            "exact source substrings",
            properties["likely_entities"]["description"],
        )
        self.assertIn(
            "exact supported comparison type",
            properties["likely_comparison_type"]["description"],
        )


class AutomatedReviewBehaviorTests(unittest.TestCase):
    def test_first_request_contains_only_original_text(self):
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {
            "message": {
                "content": json.dumps(
                    semantic_assessment().model_dump(mode="json")
                )
            }
        }

        with patch(
            "src.data.review.automated_review.requests.post",
            return_value=response,
        ) as post:
            assessment, _, _, _ = request_semantic_assessment(
                "original text",
                max_retries=1,
            )

        messages = post.call_args.kwargs["json"]["messages"]
        self.assertEqual(messages[0]["role"], "system")
        self.assertEqual(
            messages[1],
            {"role": "user", "content": "original text"},
        )
        self.assertIn(
            "Do not use any existing labels",
            messages[0]["content"],
        )
        self.assertIn(
            "ask_admission_score means admission",
            messages[0]["content"],
        )
        self.assertIn(
            "industry_job uses 1 industry and 1 job_title",
            messages[0]["content"],
        )
        self.assertEqual(assessment.likely_intent, "ask_salary")

    def test_malformed_response_retries_then_succeeds(self):
        malformed = Mock()
        malformed.raise_for_status.return_value = None
        malformed.json.return_value = {
            "message": {"content": "{bad"}
        }

        valid = Mock()
        valid.raise_for_status.return_value = None
        valid.json.return_value = {
            "message": {
                "content": json.dumps(
                    semantic_assessment().model_dump(mode="json")
                )
            }
        }

        with patch(
            "src.data.review.automated_review.requests.post",
            side_effect=[malformed, valid],
        ):
            _, _, retries, json_valid = request_semantic_assessment(
                "text",
                max_retries=3,
            )

        self.assertEqual(retries, 1)
        self.assertTrue(json_valid)

    def test_all_malformed_attempts_raise(self):
        malformed = Mock()
        malformed.raise_for_status.return_value = None
        malformed.json.return_value = {
            "message": {"content": "{bad"}
        }

        with patch(
            "src.data.review.automated_review.requests.post",
            return_value=malformed,
        ):
            with self.assertRaises(RuntimeError):
                request_semantic_assessment(
                    "text",
                    max_retries=3,
                )

    def test_disagreement_is_flagged(self):
        deterministic = DeterministicFindings(
            schema_valid=True,
            quality_errors=[],
            exact_slot_substrings_valid=True,
            normalization_valid=True,
            offsets_valid=True,
            comparison_type_valid=True,
            duplicate_message=False,
            duplicate_with=[],
            near_duplicate_candidates=[],
            existing_intent="ask_salary",
            existing_language="english",
            existing_slots=[],
            existing_comparison_type=None,
        )
        semantic = semantic_assessment(intent="ask_career_path")

        disagreements, _, recommendation = (
            _compare_semantic_assessment(
                deterministic,
                semantic,
            )
        )

        self.assertTrue(disagreements.intent_mismatch)
        self.assertEqual(
            recommendation,
            ReviewRecommendation.NEEDS_HUMAN_REVIEW,
        )

    def test_benchmark_selection_is_exact_and_broad(self):
        rows = []
        intents = [
            "compare_paths",
            "ask_admission_score",
            "ask_salary",
            "ask_university_info",
            "ask_tuition_fees",
            "ask_scholarship",
            "ask_job_requirements",
            "ask_career_path",
            "ask_university_location",
            "ask_major_courses",
            "ask_job_opportunities",
            "out_of_scope",
        ]
        languages = [
            "jordanian_arabic",
            "formal_arabic",
            "code_switching",
            "arabizi",
            "english",
        ]
        comparison_types = [
            "major_major",
            "job_job",
            "major_job",
            "industry_industry",
            "industry_job",
            "industry_major",
        ]

        line = 1
        for intent in intents:
            for language in languages:
                comparison_type = None
                if intent == "compare_paths":
                    comparison_type = comparison_types[
                        line % len(comparison_types)
                    ]
                row = draft_record(
                    line,
                    intent=intent,
                    language=language,
                    text=f"unique {line}",
                )
                row[2]["comparison_type"] = comparison_type
                rows.append(row)
                line += 1

        selected = select_benchmark_records(rows)

        self.assertEqual(len(selected), BENCHMARK_RECORD_COUNT)
        self.assertEqual(
            {row[2]["intent"] for row in selected},
            set(intents),
        )
        self.assertEqual(
            {row[2]["language"] for row in selected},
            set(languages),
        )

    def test_benchmark_preserves_source_and_runs_exactly_30(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source_path = root / "drafts.jsonl"
            output_dir = root / "automated"

            rows = [
                draft_record(
                    line,
                    text=f"unique text {line}",
                )
                for line in range(1, 31)
            ]
            source_path.write_text(
                "".join(row[1] for row in rows),
                encoding="utf-8",
            )
            source_before = source_path.read_bytes()

            def semantic_response(text, model_name):
                return (
                    semantic_assessment(),
                    0.1,
                    0,
                    True,
                )

            with patch(
                "src.data.review.automated_review.check_ollama_model"
            ), patch(
                "src.data.review.automated_review.request_semantic_assessment",
                side_effect=semantic_response,
            ) as request:
                manifest = run_benchmark(
                    drafts_path=source_path,
                    output_dir=output_dir,
                )

            source_after = source_path.read_bytes()
            result_lines = (
                output_dir / "benchmark_results.jsonl"
            ).read_text(encoding="utf-8").splitlines()

            self.assertEqual(source_before, source_after)
            self.assertEqual(request.call_count, 30)
            self.assertEqual(len(result_lines), 30)
            self.assertEqual(
                manifest.benchmark_record_count,
                30,
            )
            self.assertEqual(manifest.json_valid_count, 30)


if __name__ == "__main__":
    unittest.main()
