import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.data.review.reconcile_history import SNAPSHOTS, _index, match_record, reconcile
from src.data.review.risk_review import _digest


def rows(records):
    return [(number, "", record) for number, record in enumerate(records, 1)]


def write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )


class HistoricalMatchingTests(unittest.TestCase):
    def test_exact_record_matches_regardless_of_line_and_does_not_hide_duplicates(self):
        record = {"text": "same", "split": "train", "intent": "ask_salary"}
        status, candidates = match_record(record, _index([(500, "", record)]))
        self.assertEqual(status, "matched_identical")
        self.assertEqual(candidates[0]["source_line"], 500)
        status, candidates = match_record(record, _index(rows([record, record])))
        self.assertEqual(status, "ambiguous")
        self.assertEqual(len(candidates), 2)

    def test_text_or_id_alone_only_identifies_nonidentical_candidates(self):
        historical = {"id": "stable-1", "text": "original", "split": "train"}
        for current in (
            {"id": "stable-1", "text": "changed", "split": "train"},
            {"id": "stable-2", "text": "original", "split": "train"},
        ):
            status, candidates = match_record(historical, _index(rows([current])))
            self.assertEqual(status, "nonidentical_candidate")
            self.assertTrue(candidates[0]["differences"])

    def test_conflicting_id_and_text_are_ambiguous(self):
        historical = {"id": "a", "text": "original", "split": "train"}
        candidates = [
            {"id": "a", "text": "changed", "split": "train"},
            {"id": "b", "text": "original", "split": "train"},
        ]
        status, matches = match_record(historical, _index(rows(candidates)))
        self.assertEqual(status, "ambiguous")
        self.assertEqual([item["matching_fields"] for item in matches], [["id"], ["text"]])

    def test_absent_or_blank_text_and_id_do_not_match(self):
        historical = {"text": "", "id": "", "split": "train"}
        status, matches = match_record(
            historical, _index(rows([{"text": "", "id": "", "split": "validation"}]))
        )
        self.assertEqual((status, matches), ("unmatched", []))

    def test_line_derived_ids_are_not_used_as_matches(self):
        for value in ("123", "draft_line_123", "line-123"):
            historical = {"id": value, "text": "old", "split": "train"}
            current = {"id": value, "text": "new", "split": "train"}
            self.assertEqual(match_record(historical, _index(rows([current])))[0], "unmatched")

    def _fixture(self, root):
        old = [
            {"text": "identical", "split": "train"},
            {"text": "metadata", "split": "validation"},
            {"text": "duplicated", "split": "train"},
            {"text": "absent", "split": "train"},
        ]
        current = [
            old[0],
            {**old[1], "comparison_type": "major_major"},
            {**old[2], "intent": "one"},
            {**old[2], "intent": "two"},
        ]
        review_dir = root / "data" / "review"
        sample = review_dir / "review_sample.jsonl"
        draft = root / "data" / "drafts" / "generated_drafts.jsonl"
        write_jsonl(sample, [
            {
                "review_id": f"RVW-{index}",
                "source_file": "generated_drafts.jsonl",
                "source_line": 999,
                "record": record,
                "review": {"status": "approved"},
            }
            for index, record in enumerate(old, 1)
        ])
        write_jsonl(draft, current)
        for name in SNAPSHOTS:
            write_jsonl(root / "data" / "backups" / name, old)
        manifest_path = review_dir / "risk_based_20261219" / "manifest.json"
        manifest_path.parent.mkdir(parents=True)
        manifest_path.write_text(json.dumps({
            "unmatched_historical_review_ids": [f"RVW-{index}" for index in range(1, 5)],
            "source_sha256": {
                "data/review/review_sample.jsonl": _digest(sample.read_bytes()),
                "data/drafts/generated_drafts.jsonl": _digest(draft.read_bytes()),
            },
        }), encoding="utf-8")
        return draft, sample

    def test_report_provenance_no_transfers_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            draft, sample = self._fixture(root)
            before = draft.read_bytes(), sample.read_bytes()
            report = reconcile(root, "first.json")
            second = reconcile(root, "second.json")
            self.assertEqual(report, second)
            self.assertEqual(report["counts"], {
                "matched_identical": 1, "nonidentical_candidate": 1,
                "unmatched": 1, "ambiguous": 1,
            })
            self.assertTrue(all(not item["decision_transferred"] for item in report["results"]))
            self.assertEqual(report["results"][1]["current_candidates"][0]["differences"]["comparison_type"],
                             {"historical": {"present": False},
                              "current": {"present": True, "value": "major_major"}})
            self.assertEqual(before, (draft.read_bytes(), sample.read_bytes()))
            with self.assertRaises(FileExistsError):
                reconcile(root, "first.json")

    def test_rejects_stale_source_and_protected_split(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            draft, _ = self._fixture(root)
            with draft.open("a", encoding="utf-8") as file:
                file.write("\n")
            with self.assertRaisesRegex(ValueError, "changed since"):
                reconcile(root, "stale.json")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            draft, _ = self._fixture(root)
            write_jsonl(draft, [{"text": "blocked", "split": "test"}])
            with self.assertRaisesRegex(ValueError, "only train/validation"):
                reconcile(root, "blocked.json")

    def test_rejects_protected_alias_before_reading(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            self._fixture(root)
            draft = root / "data" / "drafts" / "generated_drafts.jsonl"
            resolve = Path.resolve

            def resolved(path, *args, **kwargs):
                if path == draft:
                    return root / "data" / "test" / "protected_test.jsonl"
                return resolve(path, *args, **kwargs)

            with patch.object(Path, "resolve", resolved), patch(
                "src.data.review.reconcile_history._read_jsonl"
            ) as read:
                with self.assertRaisesRegex(ValueError, "protected test"):
                    reconcile(root, "blocked.json")
                read.assert_not_called()


if __name__ == "__main__":
    unittest.main()
