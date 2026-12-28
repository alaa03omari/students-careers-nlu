import json
import os
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api import review_routes
from src.data.careers import queue as review_queue
from src.data.careers import review as review_ledger
from src.data.careers.build import digest, encode


def _make_row_and_summary(split, base_row):
    row = deepcopy(base_row)
    raw = encode(row) + "\n"
    return row, raw, digest(raw)


class ReviewApiTests(unittest.TestCase):
    def setUp(self):
        self.app = FastAPI()
        self.app.include_router(review_routes.router)
        self.client = TestClient(self.app)
        self.train_row = next(review_ledger.candidates("train"))

    def test_blind_notes_hidden_until_second_review(self):
        row = deepcopy(self.train_row)
        rid = row["record"]["id"]
        first = dict(review_ledger.blank(row), decision="review_1", reviewer="fixture-stage-1",
                     reason="PRIVATE_REASON", record=row["record"], emotion_evidence=row["emotion_evidence"],
                     unresolved_issues=[dict(task="slots", description="PRIVATE_NOTE", status="open")],
                     issue_tags=["PRIVATE_TAG"])
        events = [first]
        with (
            patch.object(review_routes, "candidates", side_effect=lambda split: [row] if split == "train" else []),
            patch.object(review_routes, "history", return_value=(None, events)),
            patch.object(review_routes, "verify_blind_form", return_value={}),
        ):
            for path in (f"records/train/{rid}", "queue/train", "progress"):
                response = self.client.get("/review/" + path)
                self.assertEqual(response.status_code, 200)
                self.assertNotIn("PRIVATE_", response.text)
            detail = self.client.get(f"/review/records/train/{rid}").json()
            self.assertTrue(detail["blind_mode"])
            self.assertEqual(detail["prior_reviewers"], ["fixture-stage-1"])
            self.assertIsNone(detail["comparison_reviews"])
            self.assertEqual(detail["status"]["unresolved_issues"], [])
            events.append(dict(first, reviewer="fixture-stage-2", decision="review_2"))
            detail = self.client.get(f"/review/records/train/{rid}").json()
            self.assertFalse(detail["blind_mode"])
            self.assertEqual(detail["comparison_reviews"]["review_1"]["reason"], "PRIVATE_REASON")
            self.assertEqual(detail["status"]["issue_tags"], ["PRIVATE_TAG"])

    def test_ordinary_review_rejects_protected_access_and_filters_stored_metadata(self):
        stored = {
            "test_isolation": {"test_contents_or_ids_in_report": False},
            "splits": {"test": {
                "total": 303, "records": [{"text": "PRIVATE_TEXT"}],
                "issue_tags_by_task": {"PRIVATE_TAG": 1},
                "open_unresolved_by_task": {"PRIVATE_KEY": 1, "slots": 1},
                "candidate_changes_by_task": {"intent": "PRIVATE_VALUE"},
            }},
        }
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.dict(os.environ, {"ALLOW_HELD_OUT_REVIEW": "0"}),
            patch.object(review_routes, "REPORT_JSON", Path(folder) / "report.json"),
            patch.object(review_routes, "candidates", return_value=[]) as candidates,
            patch.object(review_routes, "verify_blind_form", return_value={}),
            patch.object(review_routes, "ledger_submit") as submit,
        ):
            review_routes.REPORT_JSON.write_text(json.dumps(stored), encoding="utf8")
            for flag in ("false", "true"):
                query = "?held_out_review=" + flag
                for path in ("queue/test", "records/test/blocked"):
                    self.assertEqual(self.client.get("/review/" + path + query).status_code, 403)
                blocked = self.client.post("/review/records/test/blocked/submit", json={
                    "snapshot": "fixture", "record": {}, "reviewer": "fixture-stage-1",
                    "reason": "blocked", "decision": "review_1", "held_out_review": flag == "true",
                })
                self.assertEqual(blocked.status_code, 403)
                response = self.client.get("/review/progress" + query)
                self.assertEqual(response.status_code, 200)
                self.assertNotIn("PRIVATE_", response.text)
                self.assertFalse(response.json()["test_live_included"])
                protected = response.json()["splits"]["test"]
                self.assertEqual(protected["total"], 303)
                self.assertEqual(protected["open_unresolved_by_task"], {"slots": 1})
            submit.assert_not_called()
            self.assertEqual([call.args[0] for call in candidates.call_args_list], ["train", "validation"] * 2)

    def test_taxonomy_and_progress_expose_aggregates_without_test_ids(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ALLOW_HELD_OUT_REVIEW", None)
            tax = self.client.get("/review/taxonomy")
            self.assertEqual(tax.status_code, 200)
            body = tax.json()
            self.assertFalse(body["held_out_enabled"])
            self.assertEqual(len(body["slot_types"]), 8)
            self.assertIn("no_task", body["intents"])
            self.assertIn("out_of_scope", body["intents"])

            prog = self.client.get("/review/progress")
            self.assertEqual(prog.status_code, 200)
            pdata = prog.json()
            self.assertEqual(pdata["totals"]["total"], 2016)
            self.assertEqual(pdata["totals"]["approved_gold"], 0)
            self.assertFalse(pdata["test_live_included"])
            self.assertTrue(pdata["test_aggregate_included"])
            self.assertEqual(pdata["splits"]["test"]["total"], 303)

            raw_text = json.dumps(pdata, ensure_ascii=False)
            for test_row in review_ledger.candidates("test"):
                self.assertNotIn(test_row["record"]["id"], raw_text)
                self.assertNotIn(test_row["record"]["text"], raw_text)

    def test_test_endpoints_blocked_without_env_and_explicit_flag(self):
        test_row = next(review_ledger.candidates("test"))
        rid = test_row["record"]["id"]
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ALLOW_HELD_OUT_REVIEW", None)
            self.assertEqual(self.client.get("/review/queue/test").status_code, 403)
            self.assertEqual(self.client.get("/review/queue/test?held_out_review=true").status_code, 403)
            self.assertEqual(self.client.get(f"/review/records/test/{rid}?held_out_review=true").status_code, 403)
            resp = self.client.post(f"/review/records/test/{rid}/submit", json={
                "snapshot": digest(encode(test_row)),
                "decision": "review_1",
                "reviewer": "rev-a",
                "reason": "blocked test",
                "record": test_row["record"],
                "emotion_evidence": test_row["emotion_evidence"],
                "held_out_review": True,
            })
            self.assertEqual(resp.status_code, 403)

        with patch.dict(os.environ, {"ALLOW_HELD_OUT_REVIEW": "1"}):
            # Env alone is not enough without explicit held_out_review=true.
            self.assertEqual(self.client.get("/review/queue/test").status_code, 403)
            self.assertEqual(self.client.get(f"/review/records/test/{rid}").status_code, 403)

    def test_full_four_step_workflow_blindness_and_gates_in_temp_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dev_dir = root / "dev"
            dev_dir.mkdir()
            sealed_dir = root / "sealed"
            sealed_dir.mkdir()
            row = deepcopy(self.train_row)
            rid = row["record"]["id"]
            # Build a minimal 1-record isolated train snapshot for ledger testing.
            raw_train = encode(row) + "\n"
            (dev_dir / "train.jsonl").write_text(raw_train, encoding="utf8")
            (dev_dir / "train.blind.jsonl").write_text(encode(review_ledger.blank(row)) + "\n", encoding="utf8")
            summary = {
                "counts": {"messages": 1, "multi_segment": 0, "multi_request": 0, "repeated_intent": 0,
                           "multi_emotion": 0, "long_120": 0, "generated_candidate": 1, "imported_candidate": 0},
                "splits": {"train": {"messages": 1, "segments": 1, "slots": 0}},
                "groups": 1, "shared_groups": 0, "shared_segment_templates": 0,
                "duplicates": 0, "near_duplicates": 0,
                "distribution": {
                    "intent": {}, "slot": {}, "language": {}, "dialect": {},
                    "script_style": {}, "orthography": {}, "emotion": {}, "source": {},
                },
                "sha256": {"train": digest(raw_train)},
            }
            (dev_dir / "summary.json").write_text(json.dumps(summary), encoding="utf8")

            def fake_path_for(split):
                return dev_dir / f"{split}.jsonl"

            def fake_sync(**kwargs):
                return {"totals": {"total": 1, "approved_gold": 0}, "splits": {}, "test_isolation": {}}

            with (
                patch.object(review_ledger, "path_for", side_effect=fake_path_for),
                patch.object(review_ledger, "DEV", dev_dir),
                patch.object(review_routes, "sync_queues_and_report", side_effect=fake_sync),
                patch.object(review_routes, "REPORT_JSON", root / "missing.json"),
                patch.object(review_routes, "REPORT_MD", root / "missing.md"),
                patch.object(review_queue, "DEV", dev_dir),
            ):
                # Step 0: Blind view hides candidate labels.
                d0 = self.client.get(f"/review/records/train/{rid}").json()
                self.assertTrue(d0["blind_mode"])
                self.assertEqual(d0["next_step"], "review_1")
                self.assertIsNone(d0["comparison_reviews"])
                self.assertIsNone(d0["locked_payload"])
                self.assertNotIn("segments", d0["immutable_record"])

                # Skipping straight to approved is rejected.
                skip = self.client.post(f"/review/records/train/{rid}/submit", json={
                    "snapshot": d0["snapshot"], "decision": "approved", "reviewer": "lead",
                    "reason": "skip test", "record": row["record"], "emotion_evidence": row["emotion_evidence"],
                })
                self.assertEqual(skip.status_code, 422)
                self.assertIn("Out of sequence", skip.json()["detail"])

                # AI reviewer rejected.
                ai_resp = self.client.post(f"/review/records/train/{rid}/submit", json={
                    "snapshot": d0["snapshot"], "decision": "review_1", "reviewer": "qwen3.5",
                    "reason": "ai try", "record": row["record"], "emotion_evidence": row["emotion_evidence"],
                })
                self.assertEqual(ai_resp.status_code, 422)
                self.assertIn("AI or automated", ai_resp.json()["detail"])

                def claim(step, reviewer):
                    response = self.client.post(f"/review/records/train/{rid}/claim", json={
                        "decision": step, "reviewer": reviewer,
                    })
                    self.assertEqual(response.status_code, 200)
                    return response.json()["claim_token"]

                # Valid review_1.
                r1 = self.client.post(f"/review/records/train/{rid}/submit", json={
                    "claim_token": claim("review_1", "sara"),
                    "snapshot": d0["snapshot"], "decision": "review_1", "reviewer": "sara",
                    "reason": "independent review 1", "record": row["record"], "emotion_evidence": row["emotion_evidence"],
                })
                self.assertEqual(r1.status_code, 200)
                self.assertEqual(r1.json()["next_step"], "review_2")

                # Still blind during review_2 (review_1 payload NOT exposed).
                d1 = self.client.get(f"/review/records/train/{rid}").json()
                self.assertTrue(d1["blind_mode"])
                self.assertIsNone(d1["comparison_reviews"])
                self.assertEqual(d1["prior_reviewers"], ["sara"])

                # Duplicate reviewer rejected for review_2.
                dup = self.client.post(f"/review/records/train/{rid}/submit", json={
                    "snapshot": d1["snapshot"], "decision": "review_2", "reviewer": "Sara",
                    "reason": "duplicate", "record": row["record"], "emotion_evidence": row["emotion_evidence"],
                })
                self.assertEqual(dup.status_code, 422)
                self.assertIn("Independent reviewer", dup.json()["detail"])

                # Valid review_2 with a disagreement (flip dialect).
                rec2 = deepcopy(row["record"])
                rec2["dialect"] = "egyptian" if rec2["dialect"] != "egyptian" else "unknown"
                r2 = self.client.post(f"/review/records/train/{rid}/submit", json={
                    "claim_token": claim("review_2", "omar"),
                    "snapshot": d1["snapshot"], "decision": "review_2", "reviewer": "omar",
                    "reason": "independent review 2", "record": rec2, "emotion_evidence": row["emotion_evidence"],
                })
                self.assertEqual(r2.status_code, 200)
                self.assertEqual(r2.json()["status"]["queue_state"], "needs_adjudication")
                self.assertIn("dialect", r2.json()["status"]["disagreement_tasks"])

                # At adjudication stage, both reviews are visible side-by-side.
                d2 = self.client.get(f"/review/records/train/{rid}").json()
                self.assertFalse(d2["blind_mode"])
                self.assertIsNotNone(d2["comparison_reviews"])
                self.assertEqual(d2["next_step"], "adjudicated")

                # Adjudicate with open unresolved issue -> approval must be blocked!
                r3_open = self.client.post(f"/review/records/train/{rid}/submit", json={
                    "claim_token": claim("adjudicated", "nadia"),
                    "snapshot": d2["snapshot"], "decision": "adjudicated", "reviewer": "nadia",
                    "reason": "needs dialect check", "record": row["record"], "emotion_evidence": row["emotion_evidence"],
                    "unresolved_issues": [{"task": "dialect", "description": "ambiguous cue", "status": "open"}],
                })
                self.assertEqual(r3_open.status_code, 200)
                self.assertEqual(r3_open.json()["status"]["queue_state"], "blocked_unresolved")

                r4_blocked = self.client.post(f"/review/records/train/{rid}/submit", json={
                    "snapshot": d2["snapshot"], "decision": "approved", "reviewer": "lead",
                    "reason": "premature approve", "record": row["record"], "emotion_evidence": row["emotion_evidence"],
                })
                self.assertEqual(r4_blocked.status_code, 422)
                self.assertIn("open unresolved issues", r4_blocked.json()["detail"])

                # Now overwrite step 3 in temp dir with resolved issue to verify exact approval path.
                step3_file = dev_dir / "decisions" / rid / "3.json"
                adj = json.loads(step3_file.read_text(encoding="utf8"))
                adj["unresolved_issues"] = [{"task": "dialect", "description": "resolved as unknown", "status": "resolved"}]
                step3_file.write_text(encode(adj) + "\n", encoding="utf8")

                # Mismatched payload at approval must be rejected.
                bad_payload = deepcopy(row["record"])
                bad_payload["dialect"] = "egyptian" if bad_payload["dialect"] != "egyptian" else "unknown"
                r4_mismatch = self.client.post(f"/review/records/train/{rid}/submit", json={
                    "snapshot": d2["snapshot"], "decision": "approved", "reviewer": "lead",
                    "reason": "tampered", "record": bad_payload, "emotion_evidence": row["emotion_evidence"],
                })
                self.assertEqual(r4_mismatch.status_code, 422)
                self.assertIn("exact adjudicated payload", r4_mismatch.json()["detail"])

                # Exact approval succeeds!
                r4 = self.client.post(f"/review/records/train/{rid}/submit", json={
                    "claim_token": claim("approved", "lead"),
                    "snapshot": d2["snapshot"], "decision": "approved", "reviewer": "lead",
                    "reason": "final gold sign-off", "record": row["record"], "emotion_evidence": row["emotion_evidence"],
                })
                self.assertEqual(r4.status_code, 200)
                self.assertEqual(r4.json()["status"]["queue_state"], "approved")
                self.assertIsNone(r4.json()["next_step"])
