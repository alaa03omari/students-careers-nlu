import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from src.data.careers import queue as review_queue
from src.data.careers.build import DEV, SEALED, TARGET
from src.data.careers.review import (
    REVIEW_DIMENSIONS,
    blank,
    candidates,
    check,
    compare_annotations,
    status_detail,
)


def _event(row, decision, reviewer, reason="human verification", record=None, emotion_evidence=None, **extra):
    payload = dict(
        blank(row),
        record=deepcopy(row["record"] if record is None else record),
        emotion_evidence=deepcopy(row["emotion_evidence"] if emotion_evidence is None else emotion_evidence),
        decision=decision,
        reviewer=reviewer,
        reason=reason,
    )
    payload.update(extra)
    return payload


class CareersReviewQueueTests(unittest.TestCase):
    def setUp(self):
        self.row = next(candidates("train"))

    def test_rejects_ai_and_duplicate_reviewers(self):
        for bad_name in ("AI", "qwen3.5", "qwen", "arabert_bot", "synthetic-labeler", "ollama", "gpt-4", "llm"):
            with self.subTest(reviewer=bad_name):
                with self.assertRaisesRegex(ValueError, "AI or automated"):
                    check(self.row, [_event(self.row, "review_1", bad_name)])

        # Normal human names containing substrings like "ai" remain allowed.
        for ok_name in ("Aisha", "Zaid", "Amal", "Modeline"):
            with self.subTest(reviewer=ok_name):
                self.assertEqual(check(self.row, [_event(self.row, "review_1", ok_name)]), "in_review")

        e1 = _event(self.row, "review_1", "rev-a")
        e2 = _event(self.row, "review_2", "REV-A")
        with self.assertRaisesRegex(ValueError, "Independent reviewer"):
            check(self.row, [e1, e2])

        e2_ok = _event(self.row, "review_2", "rev-b")
        e3_dup = _event(self.row, "adjudicated", "rev-b")
        with self.assertRaisesRegex(ValueError, "Independent reviewer"):
            check(self.row, [e1, e2_ok, e3_dup])

    def test_preserves_provenance_and_blocks_approval_with_open_unresolved_issues(self):
        tampered = _event(self.row, "review_1", "rev-a", source={"source": "forged"})
        with self.assertRaisesRegex(ValueError, "Provenance changed"):
            check(self.row, [tampered])

        tampered_group = _event(self.row, "review_1", "rev-a", group="other-family")
        with self.assertRaisesRegex(ValueError, "Group changed"):
            check(self.row, [tampered_group])

        e1 = _event(self.row, "review_1", "rev-a")
        e2 = _event(self.row, "review_2", "rev-b")
        e3_open = _event(
            self.row, "adjudicated", "rev-c",
            unresolved_issues=[{"task": "dialect", "description": "Insufficient lexical cue", "status": "open"}],
        )
        detail = status_detail(self.row, [e1, e2, e3_open])
        self.assertEqual(detail["queue_state"], "blocked_unresolved")
        self.assertEqual(detail["open_issue_count"], 1)

        e4 = _event(self.row, "approved", "lead-reviewer")
        with self.assertRaisesRegex(ValueError, "open unresolved issues"):
            check(self.row, [e1, e2, e3_open, e4])

        e3_resolved = _event(
            self.row, "adjudicated", "rev-c",
            unresolved_issues=[{"task": "dialect", "description": "Confirmed unknown", "status": "resolved"}],
        )
        self.assertEqual(check(self.row, [e1, e2, e3_resolved, e4]), "approved")

    def test_compare_annotations_detects_all_review_dimensions(self):
        base = _event(self.row, "review_1", "rev-a")
        same = _event(self.row, "review_2", "rev-b")
        self.assertEqual(compare_annotations(base, same), [])
        self.assertEqual(status_detail(self.row, [base, same])["queue_state"], "agreed_awaiting_signoff")

        # Pure segment_id renaming should NOT trigger false slot_ownership or segment disagreement.
        renamed = deepcopy(same)
        old_id = renamed["record"]["segments"][0]["segment_id"]
        renamed["record"]["segments"][0]["segment_id"] = "seg_renamed_1"
        for slot in renamed["record"]["slots"]:
            if slot["segment_id"] == old_id:
                slot["segment_id"] = "seg_renamed_1"
        for cmp_item in renamed["record"]["comparisons"]:
            if cmp_item["segment_id"] == old_id:
                cmp_item["segment_id"] = "seg_renamed_1"
        self.assertEqual(compare_annotations(base, renamed), [])

        # no_task vs out_of_scope flagged explicitly.
        row_task = next(
            r for r in candidates("train")
            if any(s["intent"] == "no_task" for s in r["record"]["segments"])
        )
        ev_a = _event(row_task, "review_1", "rev-a")
        ev_b = _event(row_task, "review_2", "rev-b")
        for seg in ev_b["record"]["segments"]:
            if seg["intent"] == "no_task":
                seg["intent"] = "out_of_scope"
                break
        diffs = compare_annotations(ev_a, ev_b)
        self.assertIn("intent", diffs)
        self.assertIn("no_task_vs_out_of_scope", diffs)
        self.assertEqual(status_detail(row_task, [ev_a, ev_b])["queue_state"], "needs_adjudication")

        # Message-level axes.
        ev_lang = _event(self.row, "review_2", "rev-b")
        ev_lang["record"]["dialect"] = "egyptian" if ev_lang["record"]["dialect"] != "egyptian" else "unknown"
        ev_lang["record"]["language"] = "mixed" if ev_lang["record"]["language"] != "mixed" else "arabic"
        ev_lang["record"]["script_style"] = "other"
        ev_lang["record"]["orthography"] = "other"
        diffs_meta = compare_annotations(base, ev_lang)
        for key in ("dialect", "language", "script_style", "orthography"):
            self.assertIn(key, diffs_meta)

        # Slot ownership mismatch on same span.
        row_slot = next(r for r in candidates("train") if any(s["segment_id"] is not None for s in r["record"]["slots"]))
        s_a = _event(row_slot, "review_1", "rev-a")
        s_b = _event(row_slot, "review_2", "rev-b")
        for slot in s_b["record"]["slots"]:
            if slot["segment_id"] is not None:
                slot["segment_id"] = None
                break
        self.assertIn("slot_ownership", compare_annotations(s_a, s_b))

        # Emotion and emotion evidence mismatch.
        row_emo = next(r for r in candidates("train") if r["emotion_evidence"])
        em_a = _event(row_emo, "review_1", "rev-a")
        em_b = _event(row_emo, "review_2", "rev-b")
        em_b["record"]["emotion"] = ["neutral"]
        em_b["emotion_evidence"] = []
        diffs_emo = compare_annotations(em_a, em_b)
        self.assertIn("emotion", diffs_emo)
        self.assertIn("emotion_evidence", diffs_emo)

    def test_queue_requires_held_out_flag_for_test_and_keeps_report_isolated(self):
        with self.assertRaisesRegex(ValueError, "held_out_review=True"):
            review_queue.sync_queues_and_report(splits=("test",), held_out_review=False, write=False)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with (
                patch.object(review_queue, "REPORT_JSON", root / "coverage.json"),
                patch.object(review_queue, "REPORT_MD", root / "coverage.md"),
                patch.object(review_queue, "blind_path", side_effect=lambda s: (SEALED / "blind.jsonl") if s == "test" else (DEV / f"{s}.blind.jsonl")),
                patch.object(review_queue, "queue_path", side_effect=lambda s: root / ("protected" if s == "test" else "dev") / f"{s}.queue.jsonl"),
                patch.object(review_queue, "SEALED", root / "protected"),
            ):
                report = review_queue.sync_queues_and_report(held_out_review=True, write=True)
                self.assertEqual(report["totals"]["total"], 2016)
                self.assertEqual(report["totals"]["approved_gold"], 0)
                self.assertEqual({s: report["splits"][s]["total"] for s in TARGET}, TARGET)
                self.assertFalse(report["test_isolation"]["test_contents_or_ids_in_report"])
                self.assertEqual(set(report["review_dimensions"]), set(REVIEW_DIMENSIONS))

                # Ensure ZERO test record IDs or texts appear in either report artifact.
                report_text = (root / "coverage.json").read_text(encoding="utf8") + (root / "coverage.md").read_text(encoding="utf8")
                for test_row in candidates("test"):
                    self.assertNotIn(test_row["record"]["id"], report_text)
                    self.assertNotIn(test_row["record"]["text"], report_text)

                # Ensure queue entries do NOT leak candidate annotations before adjudication.
                first_entry = json.loads((root / "dev/train.queue.jsonl").read_text(encoding="utf8").splitlines()[0])
                for forbidden in ("segments", "slots", "emotion", "emotion_evidence", "comparisons", "language", "dialect", "changes_vs_candidate_tasks"):
                    self.assertNotIn(forbidden, first_entry)
                self.assertEqual(first_entry["review_state"], "pending_review")

    def test_generated_queues_exist_and_cover_all_2016_records(self):
        counts = {}
        seen = set()
        for split in TARGET:
            qpath = review_queue.queue_path(split)
            self.assertTrue(qpath.exists(), f"Missing queue file: {qpath}")
            if split == "test":
                self.assertTrue(qpath.resolve().is_relative_to(SEALED.resolve()))
            else:
                self.assertTrue(qpath.resolve().is_relative_to(DEV.resolve()))
            lines = qpath.read_text(encoding="utf8").splitlines()
            counts[split] = len(lines)
            for line in lines:
                entry = json.loads(line)
                self.assertEqual(entry["split"], split)
                self.assertNotIn(entry["id"], seen)
                seen.add(entry["id"])
        self.assertEqual(counts, TARGET)
        self.assertEqual(len(seen), 2016)
        self.assertTrue(review_queue.REPORT_JSON.exists())
        self.assertTrue(review_queue.REPORT_MD.exists())
