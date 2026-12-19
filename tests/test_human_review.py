import json
import os
import sqlite3
import tempfile
import unittest
from contextlib import closing
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from src.data.prepare_batch import create_record
from src.data.normalization import normalize_text
from src.data.review.human_review import decide, list_batch, main, promote, recover, show_record
from src.data.review.risk_review import _digest


def draft(text, split="train", intent="ask_salary", slots=None):
    return {
        "text": text, "intent": intent, "language": "english",
        "slots": slots or [], "split": split,
    }


def write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )


class HumanReviewTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.records = [
            draft("What is the salary of a nurse?", slots=[{"name": "job_title", "value": "nurse"}]),
            draft("What are nurse job opportunities?", slots=[{"name": "job_title", "value": "nurse"}]),
            draft("Please reject this example"),
            draft("Please revise this example"),
            draft("What is the salary of a pilot?", split="validation"),
            draft("nurse and nurse"),
            {
                "text": "شو معدل إدارة الأعمال؟", "intent": "ask_admission_score",
                "language": "jordanian_arabic",
                "slots": [{"name": "major", "value": "إدارة الأعمال"}], "split": "train",
            },
            draft("Identical message in two splits", split="train"),
            draft("Identical message in two splits", split="validation"),
            draft("مرحبا"),
        ]
        draft_path = self.root / "data" / "drafts" / "generated_drafts.jsonl"
        write_jsonl(draft_path, self.records)
        lines = draft_path.read_text(encoding="utf-8").splitlines(keepends=True)
        plan = []
        template = []
        for line, (raw, record) in enumerate(zip(lines, self.records), 1):
            source_hash = _digest(raw.encode("utf-8"))
            review_id = f"draft_line_{line}"
            plan.append({
                "source_line": line, "source_sha256": source_hash, "record": record,
                "batch": 1, "review_id": review_id, "risk_score": 0,
            })
            template.append({
                "review_id": review_id, "source_sha256": source_hash, "status": "pending",
                "reviewer": None, "notes": "", "intent_correct": None, "slots_correct": None,
                "entity_boundaries_correct": None, "language_correct": None, "naturalness_ok": None,
                "corrected_intent": None, "corrected_slots": None, "rejection_reason": None,
            })
        review_dir = self.root / "data" / "review" / "risk_based_20261219"
        write_jsonl(review_dir / "plan.jsonl", plan)
        write_jsonl(review_dir / "human_reviews.jsonl", template)
        (review_dir / "manifest.json").write_text(json.dumps({
            "draft_count": len(plan),
            "source_sha256": {"data/drafts/generated_drafts.jsonl": _digest(draft_path.read_bytes())},
        }), encoding="utf-8")
        self.dataset = self.root / "data" / "raw" / "dataset.jsonl"
        existing = create_record(
            "existing", "What is the salary of a pilot?", "english", "ask_salary", [], "train",
        )
        write_jsonl(self.dataset, [existing.model_dump(mode="json")])
        self.ledger = self.root / "data" / "review" / "human_review_ledger.sqlite3"

    def test_approval_correction_rejection_revision_and_ledger(self):
        original = self.dataset.read_bytes()
        decide(self.root, "draft_line_1", "Alice", "approved", confirm=True)
        decide(self.root, "draft_line_2", "Bob", "approved",
               corrections={"intent": "ask_job_opportunities"}, confirm=True)
        decide(self.root, "draft_line_3", "Alice", "rejected", reason="Out of scope")
        decide(self.root, "draft_line_4", "Bob", "needs_revision", reason="Unclear")
        self.assertEqual(self.dataset.read_bytes(), original)
        result = promote(self.root, 1)
        self.assertEqual(result["promoted"], 2)
        rows = [json.loads(line) for line in self.dataset.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[1]["slots"][0]["value"], "nurse")
        self.assertEqual(rows[1]["normalized_text"][rows[1]["slots"][0]["start"]:rows[1]["slots"][0]["end"]], "nurse")
        self.assertEqual(rows[2]["intent"], "ask_job_opportunities")
        history = show_record(self.root, "draft_line_2")["decision_history"][0]
        self.assertEqual(history["reviewer"], "Bob")
        self.assertIn("+00:00", history["reviewed_at"])
        self.assertEqual(history["original_json"]["intent"], "ask_salary")
        self.assertEqual(history["corrections_json"]["intent"], "ask_job_opportunities")
        self.assertTrue(history["validation_json"]["valid"])
        statuses = {row["review_id"]: row for row in list_batch(self.root, 1)}
        self.assertTrue(statuses["draft_line_1"]["promoted"])
        self.assertEqual(statuses["draft_line_3"]["status"], "rejected")
        self.assertEqual(statuses["draft_line_4"]["status"], "needs_revision")
        with closing(sqlite3.connect(self.ledger)) as connection:
            self.assertEqual(connection.execute("SELECT state FROM promotions").fetchone()[0], "committed")
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM promotion_items").fetchone()[0], 2)
        with self.assertRaisesRegex(ValueError, "No unpromoted"):
            promote(self.root, 1)

    def test_validation_requires_confirmation_correct_offsets_and_reasons(self):
        with self.assertRaisesRegex(ValueError, "explicit confirmation"):
            decide(self.root, "draft_line_1", "Alice", "approved")
        with self.assertRaisesRegex(ValueError, "reason"):
            decide(self.root, "draft_line_3", "Alice", "rejected")
        with self.assertRaises(ValueError):
            decide(self.root, "draft_line_1", "Alice", "approved", confirm=True,
                   corrections={"slots": [{"name": "job_title", "value": "nurse", "start": 0, "end": 5}]})
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            decide(self.root, "draft_line_6", "Alice", "approved", confirm=True,
                   corrections={"slots": [{"name": "job_title", "value": "nurse"}]})
        decide(self.root, "draft_line_6", "Alice", "approved", confirm=True,
               corrections={"slots": [{"name": "job_title", "value": "nurse", "start": 0, "end": 5}]})
        self.assertEqual(promote(self.root, 1)["promoted"], 1)

    def test_invalid_candidate_can_be_rejected_but_not_approved(self):
        bad = {"slots": [{"name": "job_title", "value": "not present"}]}
        with self.assertRaises(ValueError):
            decide(self.root, "draft_line_1", "Alice", "approved", confirm=True, corrections=bad)
        decide(self.root, "draft_line_1", "Alice", "needs_revision", reason="Slot absent", corrections=bad)
        entry = show_record(self.root, "draft_line_1")["decision_history"][0]
        self.assertFalse(entry["validation_json"]["valid"])
        with self.assertRaisesRegex(ValueError, "No unpromoted"):
            promote(self.root, 1)

    def test_arabic_normalization_and_offsets_on_approval(self):
        decide(self.root, "draft_line_7", "Alice", "approved", confirm=True)
        promote(self.root, 1)
        row = json.loads(self.dataset.read_text(encoding="utf-8").splitlines()[-1])
        slot = row["slots"][0]
        self.assertEqual(row["normalized_text"], normalize_text(row["text"]))
        self.assertEqual(slot["value"], normalize_text("إدارة الأعمال"))
        self.assertEqual(row["normalized_text"][slot["start"]:slot["end"]], slot["value"])

    def test_latest_decision_controls_promotion(self):
        decide(self.root, "draft_line_1", "Alice", "approved", confirm=True)
        decide(self.root, "draft_line_1", "Alice", "needs_revision", reason="Reconsider")
        with self.assertRaisesRegex(ValueError, "No unpromoted"):
            promote(self.root, 1)
        decide(self.root, "draft_line_1", "Alice", "approved", confirm=True)
        self.assertEqual(promote(self.root, 1)["promoted"], 1)
        with self.assertRaisesRegex(ValueError, "promoted record"):
            decide(self.root, "draft_line_1", "Alice", "rejected", reason="Too late")
        self.assertEqual(len(show_record(self.root, "draft_line_1")["decision_history"]), 3)

    def test_prevents_duplicate_approved_id(self):
        plan = self.root / "data" / "review" / "risk_based_20261219" / "plan.jsonl"
        item = json.loads(plan.read_text(encoding="utf-8").splitlines()[0])
        existing = create_record(
            "HUM-" + item["source_sha256"], "An unrelated approved sentence",
            "english", "ask_salary", [], "train",
        )
        write_jsonl(self.dataset, [existing.model_dump(mode="json")])
        before = self.dataset.read_bytes()
        decide(self.root, "draft_line_1", "Alice", "approved", confirm=True)
        with self.assertRaisesRegex(ValueError, "Duplicate approved record ID"):
            promote(self.root, 1)
        self.assertEqual(self.dataset.read_bytes(), before)

    def test_prevents_cross_split_duplicate_and_preserves_dataset(self):
        original = self.dataset.read_bytes()
        decide(self.root, "draft_line_5", "Alice", "approved", confirm=True)
        with self.assertRaisesRegex(ValueError, "split leakage"):
            promote(self.root, 1)
        self.assertEqual(self.dataset.read_bytes(), original)
        with closing(sqlite3.connect(self.ledger)) as connection:
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM promotions").fetchone()[0], 0)

    def test_batch_with_cross_split_duplicate_fails_as_a_whole(self):
        before = self.dataset.read_bytes()
        decide(self.root, "draft_line_8", "Alice", "approved", confirm=True)
        decide(self.root, "draft_line_9", "Alice", "approved", confirm=True)
        with self.assertRaisesRegex(ValueError, "split leakage"):
            promote(self.root, 1)
        self.assertEqual(self.dataset.read_bytes(), before)

    def test_quality_failures_block_approval_but_can_be_recorded_for_revision(self):
        with self.assertRaisesRegex(ValueError, "English must not contain Arabic"):
            decide(self.root, "draft_line_10", "Alice", "approved", confirm=True)
        decide(self.root, "draft_line_10", "Alice", "needs_revision", reason="Wrong language")
        entry = show_record(self.root, "draft_line_10")["decision_history"][0]
        self.assertFalse(entry["validation_json"]["valid"])
        self.assertIn("English must not contain Arabic", entry["validation_json"]["error"])

    def test_interruption_before_atomic_replace_recovers(self):
        before = self.dataset.read_bytes()
        decide(self.root, "draft_line_1", "Alice", "approved", confirm=True)
        with patch("src.data.review.human_review.os.replace", side_effect=OSError("interrupted")):
            with self.assertRaisesRegex(OSError, "interrupted"):
                promote(self.root, 1)
        self.assertEqual(before, self.dataset.read_bytes())
        with self.assertRaisesRegex(RuntimeError, "recover"):
            decide(self.root, "draft_line_2", "Alice", "rejected", reason="No")
        recover(self.root)
        self.assertEqual(len(self.dataset.read_text(encoding="utf-8").splitlines()), 2)
        with closing(sqlite3.connect(self.ledger)) as connection:
            self.assertEqual(connection.execute("SELECT state FROM promotions").fetchone()[0], "committed")

    def test_interruption_after_replace_recovers_without_duplicate(self):
        decide(self.root, "draft_line_1", "Alice", "approved", confirm=True)
        real_replace = os.replace

        def replace_then_interrupt(source, target):
            real_replace(source, target)
            raise OSError("interrupted after replacement")

        with patch("src.data.review.human_review.os.replace", side_effect=replace_then_interrupt):
            with self.assertRaisesRegex(OSError, "interrupted"):
                promote(self.root, 1)
        self.assertEqual(len(self.dataset.read_text(encoding="utf-8").splitlines()), 2)
        recover(self.root)
        self.assertEqual(len(self.dataset.read_text(encoding="utf-8").splitlines()), 2)

    def test_recovery_refuses_concurrent_dataset_change(self):
        decide(self.root, "draft_line_1", "Alice", "approved", confirm=True)
        with patch("src.data.review.human_review.os.replace", side_effect=OSError("interrupted")):
            with self.assertRaises(OSError):
                promote(self.root, 1)
        with self.dataset.open("ab") as file:
            file.write(b"\n")
        changed = self.dataset.read_bytes()
        with self.assertRaisesRegex(RuntimeError, "manual recovery"):
            recover(self.root)
        self.assertEqual(self.dataset.read_bytes(), changed)

    def test_edited_template_or_draft_is_never_silently_ignored(self):
        template = self.root / "data" / "review" / "risk_based_20261219" / "human_reviews.jsonl"
        records = [json.loads(line) for line in template.read_text(encoding="utf-8").splitlines()]
        records[0]["notes"] = "Already reviewed elsewhere"
        write_jsonl(template, records)
        with self.assertRaisesRegex(ValueError, "human input"):
            list_batch(self.root, 1)
        self.assertFalse(self.ledger.exists())

    def test_never_reads_protected_test_data(self):
        original = Path.read_bytes

        def guarded(path):
            if "test" in path.relative_to(self.root).parts:
                self.fail("Protected test data accessed")
            return original(path)

        with patch.object(Path, "read_bytes", guarded):
            decide(self.root, "draft_line_1", "Alice", "approved", confirm=True)
            promote(self.root, 1)

    def test_cli_batch_review_with_corrections_and_promotion(self):
        corrections = self.root / "corrections.json"
        corrections.write_text(json.dumps({"intent": "ask_job_opportunities"}), encoding="utf-8")
        with patch("src.data.review.human_review.ROOT", self.root), redirect_stdout(StringIO()):
            main(["list", "--batch", "1"])
            main(["show", "--review-id", "draft_line_2"])
            main(["decide", "--review-id", "draft_line_2", "--reviewer", "Alice",
                  "--status", "approved", "--confirm", "--corrections", str(corrections)])
            main(["promote", "--batch", "1"])
        row = json.loads(self.dataset.read_text(encoding="utf-8").splitlines()[-1])
        self.assertEqual(row["intent"], "ask_job_opportunities")

    def test_cli_rejects_protected_correction_path_before_reading(self):
        protected = self.root / "data" / "test" / "protected_test.jsonl"
        with patch("src.data.review.human_review.ROOT", self.root), patch.object(Path, "read_text") as read:
            with self.assertRaisesRegex(ValueError, "protected test"):
                main(["decide", "--review-id", "draft_line_1", "--reviewer", "Alice",
                      "--status", "approved", "--confirm", "--corrections", str(protected)])
            read.assert_not_called()


if __name__ == "__main__":
    unittest.main()
