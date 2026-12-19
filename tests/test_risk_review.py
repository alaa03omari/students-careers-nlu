import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.data.generation.config import INTENTS, LANGUAGE_COUNTS
from src.data.review.risk_review import (
    _audit_signals,
    _order_batches,
    _read_jsonl,
    create_review_plan,
)
from src.data.validate_drafts import ComparisonType


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def synthetic_items():
    rows = []
    comparison_types = [value.value for value in ComparisonType]
    for intent in INTENTS:
        for language in LANGUAGE_COUNTS:
            count = 6 if intent == "compare_paths" and language == "english" else 1
            for number in range(count):
                record = {
                    "text": f"compare alpha and beta unique {len(rows)}",
                    "intent": intent,
                    "language": language,
                    "slots": [],
                    "split": "validation" if len(rows) % 4 == 0 else "train",
                }
                if intent == "compare_paths":
                    record["comparison_type"] = comparison_types[number]
                rows.append({"record": record, "risk_score": 0, "source_line": len(rows) + 1})
    return rows


def automated_result(line, raw):
    return {
        "record_id": f"draft_line_{line}",
        "source_file": "generated_drafts.jsonl",
        "source_line": line,
        "source_sha256": hashlib.sha256(raw.encode("utf-8")).hexdigest(),
        "model_name": "benchmark-model",
        "reviewed_at": "2026-01-01T00:00:00Z",
        "deterministic_findings": {
            "schema_valid": True, "quality_errors": [],
            "exact_slot_substrings_valid": True, "normalization_valid": True,
            "offsets_valid": True, "comparison_type_valid": True,
            "duplicate_message": False, "duplicate_with": [],
            "near_duplicate_candidates": [], "existing_intent": "ask_salary",
            "existing_language": "english", "existing_slots": [],
            "existing_comparison_type": None,
        },
        "semantic_findings": {
            "likely_intent": "ask_salary", "likely_language": "english",
            "likely_entities": [], "likely_comparison_type": None,
            "linguistic_quality": "natural", "issues": [], "confidence": 0.9,
        },
        "disagreements": {
            "intent_mismatch": True, "language_mismatch": False,
            "slot_mismatch": False, "comparison_type_mismatch": False,
        },
        "confidence": 0.9, "recommendation": "needs_human_review",
        "retry_count": 0, "latency_seconds": 1.0, "json_valid": True,
    }


class RiskReviewTests(unittest.TestCase):
    def test_coverage_prioritization_sampling_and_seed(self):
        items = synthetic_items()
        for item in items[:25]:
            item["risk_score"] = 20
        first = _order_batches(items, seed=42, batch_size=30, low_quota=6)
        again = _order_batches(synthetic_scored_items(), seed=42, batch_size=30, low_quota=6)
        different = _order_batches(synthetic_scored_items(), seed=43, batch_size=30, low_quota=6)
        first_lines = [[item["source_line"] for item in batch] for batch in first]
        self.assertEqual(first_lines, [[item["source_line"] for item in batch] for batch in again])
        self.assertNotEqual(first_lines, [[item["source_line"] for item in batch] for batch in different])
        records = [item["record"] for item in first[0]]
        self.assertEqual({r["intent"] for r in records}, set(INTENTS))
        self.assertEqual({r["language"] for r in records}, set(LANGUAGE_COUNTS))
        self.assertEqual(
            {r["comparison_type"] for r in records if r["intent"] == "compare_paths"},
            {value.value for value in ComparisonType},
        )
        self.assertEqual({r["split"] for r in records}, {"train", "validation"})
        self.assertGreaterEqual(sum(item["risk_score"] == 0 for item in first[0]), 6)
        self.assertEqual([item["risk_score"] for item in first[0]],
                         sorted((item["risk_score"] for item in first[0]), reverse=True))
        self.assertEqual(len({line for batch in first_lines for line in batch}), len(items))

    def _fixture(self, root):
        records = [item["record"] for item in synthetic_items()]
        draft = root / "data" / "drafts" / "generated_drafts.jsonl"
        write_jsonl(draft, records)
        write_jsonl(root / "data" / "raw" / "dataset.jsonl", [
            {"text": "approved unique", "split": "train"}
        ])
        raw = draft.read_text(encoding="utf-8").splitlines(keepends=True)
        review_dir = root / "data" / "review"
        write_jsonl(review_dir / "automated" / "benchmark_results.jsonl",
                    [automated_result(1, raw[0])])
        (review_dir / "automated" / "benchmark_manifest.json").write_text(json.dumps({
            "status": "COMPLETED", "benchmark_record_count": 1,
            "source_sha256": hashlib.sha256(draft.read_bytes()).hexdigest(),
        }), encoding="utf-8")
        write_jsonl(review_dir / "review_sample.jsonl", [{
            "source_file": "generated_drafts.jsonl", "source_line": 999,
            "record": records[1], "review_id": "old-review",
            "review": {"status": "needs_revision"},
        }, {
            "source_file": "generated_drafts.jsonl", "source_line": 2,
            "record": {"text": "historical only"}, "review_id": "unmatched",
            "review": {"status": "pending"},
        }])
        return draft

    def test_plan_provenance_separate_reviews_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            draft = self._fixture(root)
            before = draft.read_bytes()
            real_read_bytes = Path.read_bytes

            def guarded_read(path):
                if "test" in path.relative_to(root).parts:
                    self.fail("Protected test path accessed")
                return real_read_bytes(path)

            with patch.object(Path, "read_bytes", guarded_read):
                manifest = create_review_plan(root, "first")
                create_review_plan(root, "second")
            output = root / "data" / "review" / "first"
            plan = [json.loads(line) for line in (output / "plan.jsonl").read_text(encoding="utf-8").splitlines()]
            reviews = [json.loads(line) for line in (output / "human_reviews.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(before, draft.read_bytes())
            self.assertEqual((output / "plan.jsonl").read_bytes(),
                             (root / "data" / "review" / "second" / "plan.jsonl").read_bytes())
            self.assertEqual(manifest["matched_historical_reviews"], 1)
            self.assertEqual(manifest["unmatched_historical_review_ids"], ["unmatched"])
            by_line = {item["source_line"]: item for item in plan}
            self.assertIn("disagreement:intent_mismatch", by_line[1]["risk_reasons"])
            self.assertIn("human:previous_needs_attention", by_line[2]["risk_reasons"])
            self.assertTrue(all(review["status"] == "pending" and review["reviewer"] is None
                                for review in reviews))
            self.assertEqual(len(plan), len(reviews))
            with self.assertRaises(FileExistsError):
                create_review_plan(root, "first")

    def test_rejects_protected_split_before_audit_or_model_results(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            draft = self._fixture(root)
            records = [json.loads(line) for line in draft.read_text(encoding="utf-8").splitlines()]
            records[0]["split"] = "test"
            write_jsonl(draft, records)
            with patch("src.data.review.risk_review.audit_drafts") as audit:
                with self.assertRaisesRegex(ValueError, "only train/validation"):
                    create_review_plan(root, "blocked")
                audit.assert_not_called()
            self.assertFalse((root / "data" / "review" / "blocked").exists())

    def test_rejects_stale_automated_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            draft = self._fixture(root)
            with draft.open("a", encoding="utf-8") as file:
                file.write("\n")
            with self.assertRaisesRegex(ValueError, "does not match drafts"):
                create_review_plan(root, "blocked")

    def test_duplicate_and_leakage_signals_cover_both_drafts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            draft = self._fixture(root)
            records = [json.loads(line) for line in draft.read_text(encoding="utf-8").splitlines()]
            records[1]["text"] = records[0]["text"]
            records[1]["split"] = "train"
            records[0]["split"] = "validation"
            write_jsonl(draft, records)
            _, rows = _read_jsonl(draft)
            _, approved = _read_jsonl(root / "data" / "raw" / "dataset.jsonl")
            signals, _ = _audit_signals(root, rows, approved)
            for line in (1, 2):
                self.assertIn("validation:duplicate_message_internal", signals[line])
                self.assertIn("validation:train_validation_leakage", signals[line])

    def test_rejects_protected_path_alias_before_reading_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            self._fixture(root)
            original_resolve = Path.resolve
            draft = root / "data" / "drafts" / "generated_drafts.jsonl"

            def resolved(path, *args, **kwargs):
                if path == draft:
                    return root / "data" / "test" / "protected_test.jsonl"
                return original_resolve(path, *args, **kwargs)

            with patch.object(Path, "resolve", resolved), patch(
                "src.data.review.risk_review._read_jsonl"
            ) as read:
                with self.assertRaisesRegex(ValueError, "protected test"):
                    create_review_plan(root, "blocked")
                read.assert_not_called()


def synthetic_scored_items():
    items = synthetic_items()
    for item in items[:25]:
        item["risk_score"] = 20
    return items


if __name__ == "__main__":
    unittest.main()
