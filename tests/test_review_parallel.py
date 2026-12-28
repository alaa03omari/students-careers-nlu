"""Concurrent API requests against disposable fixtures, never the real ledger."""
import json
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api import review_routes as routes
from src.data.careers import build, coordination, queue, review
from src.data.v2_normalization import normalize_with_offsets


def race(n, fn):
    gate = threading.Barrier(n, timeout=20)

    def run(i):
        gate.wait()
        return fn(i)

    with ThreadPoolExecutor(max_workers=n) as pool:
        return list(pool.map(run, range(n)))


class ParallelReview(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        dev = root / "dev"
        dev.mkdir()
        self.dev = dev
        for module in (review, build, queue):
            stack.enter_context(patch.object(module, "DEV", dev))
        for module in (queue, routes):
            stack.enter_context(patch.object(module, "REPORT_JSON", root / "coverage.json"))
        stack.enter_context(patch.object(queue, "REPORT_MD", root / "coverage.md"))
        stack.enter_context(patch.object(queue, "ROOT", root))
        stack.enter_context(patch.object(build, "SEALED", root / "forbidden"))
        stack.enter_context(patch.dict(build.TARGET, train=32, validation=2))
        self.addCleanup(queue._last_refresh.pop, dev, None)

        summary = dict(sha256={}, counts=dict(messages=34, multi_segment=0, multi_request=0,
                       repeated_intent=0, multi_emotion=0, long_120=0, generated_candidate=34,
                       imported_candidate=0), splits={}, groups=1, shared_groups=0,
                       shared_segment_templates=0, duplicates=0, near_duplicates=0,
                       distribution={k: {} for k in ("intent", "slot", "language", "dialect",
                                                      "script_style", "orthography", "emotion", "source")})
        self.rows = {}
        for split in ("train", "validation"):
            rows = []
            for i in range(build.TARGET[split]):
                rid = f"{split}-{i}"
                text = f"🎓 مراجعة مؤقتة {i}"
                norm = normalize_with_offsets(text)
                record = dict(schema_version="2.0", normalization_version=norm.normalization_version,
                              id=rid, text=text, normalized_text=norm.normalized_text, split=split,
                              language="arabic", dialect="unknown", orthography="informal_arabic",
                              script_style="arabic_script", emotion=["neutral"], slots=[], comparisons=[],
                              segments=[dict(segment_id="s1", intent="no_task", dialogue_act="statement",
                                             start=0, end=len(text))])
                row = dict(record=record, group="fixture", status="generated_candidate",
                           provenance={"source": "temporary"}, emotion_evidence=[])
                build.validate(row)
                self.rows[rid] = row
                rows.append(row)
            raw = "".join(build.encode(r) + "\n" for r in rows)
            build.path_for(split).write_text(raw, encoding="utf8")
            queue.blind_path(split).write_text("".join(build.encode(review.blank(r)) + "\n"
                                                       for r in rows), encoding="utf8")
            summary["sha256"][split] = build.digest(raw)
        (dev / "summary.json").write_text(json.dumps(summary), encoding="utf8")
        app = FastAPI()
        app.include_router(routes.router)
        self.client = stack.enter_context(TestClient(app))
        self.url = "/review/records/train/train-0/"

    def body(self, lease, reviewer):
        record = lease["record_detail"]
        return dict(claim_token=lease["claim_token"], reviewer=reviewer, reason="PRIVATE_REASON",
                    snapshot=record["snapshot"], decision=record["next_step"],
                    record=self.rows[record["id"]]["record"], issue_tags=["PRIVATE_TAG"],
                    unresolved_issues=[dict(task="intent", description="PRIVATE_NOTE")])

    def test_competing_claims_and_duplicate_submit(self):
        responses = race(8, lambda i: self.client.post(self.url + "claim", json={
            "reviewer": str(i), "decision": "review_1"}))
        self.assertCountEqual([r.status_code for r in responses], [200] + [409] * 7)
        i = next(i for i, r in enumerate(responses) if r.status_code == 200)
        body = self.body(responses[i].json(), str(i))
        for invalid in (dict(claim_token=None), dict(reviewer="other"), dict(claim_token="wrong")):
            self.assertEqual(self.client.post(self.url + "submit", json={**body, **invalid}).status_code, 409)
        with self.assertRaises(coordination.Conflict):
            review.submit("train", dict(id="train-0", emotion_evidence=[],
                                        **{k: v for k, v in body.items() if k != "claim_token"}))
        result = race(8, lambda _: self.client.post(self.url + "submit", json=body))
        self.assertCountEqual([r.status_code for r in result], [200] + [409] * 7)
        self.assertEqual(len(list(self.dev.rglob("decisions/*/*.json"))), 1)
        step = {"decision": "review_2", "reviewer": str(i)}
        self.assertEqual(self.client.post(self.url + "claim", json=step).status_code, 409)
        second = self.client.post(self.url + "claim", json={**step, "reviewer": "independent"})
        self.assertEqual(second.status_code, 200)
        self.assertTrue(second.json()["record_detail"]["blind_mode"])
        for response in (second, self.client.get("/review/queue/train"), self.client.get("/review/progress")):
            self.assertNotIn("PRIVATE_", response.text)
            self.assertNotIn(body["claim_token"], response.text)

    def test_parallel_next_and_persisted_coverage(self):
        claims = race(8, lambda i: self.client.post("/review/next/train?state=pending_review",
                                                    json={"reviewer": str(i)}).json())
        ids = [c["record_detail"]["id"] for c in claims]
        self.assertEqual(len(set(ids)), 8)
        results = race(8, lambda i: self.client.post(f"/review/records/train/{ids[i]}/submit",
                                                     json=self.body(claims[i], str(i))))
        self.assertTrue(all(r.status_code == 200 and r.json()["reports_refreshed"] for r in results))
        for i, rid in enumerate(ids):
            _, events = review.history("train", self.rows[rid])
            self.assertEqual(len(events), 1)
            self.assertEqual(events[0]["reviewer"], str(i))
            self.assertEqual(events[0]["source"], self.rows[rid]["provenance"])
            self.assertTrue(events[0]["recorded_at"])
            self.assertNotIn("claim_token", events[0])
        report = json.loads(queue.REPORT_JSON.read_text(encoding="utf8"))
        self.assertEqual(report["totals"]["in_review"], 8)
        self.assertEqual(report["totals"]["unreviewed"], 26)
        raw = queue.queue_path("train").read_text(encoding="utf8")
        self.assertEqual(report["splits"]["train"]["queue_sha256"], build.digest(raw))
        self.assertEqual(sum(json.loads(r)["review_state"] == "in_review" for r in raw.splitlines()), 8)
        self.assertNotIn("PRIVATE_", raw)
        self.assertEqual(self.client.get("/review/progress").json()["totals"]["in_review"], 8)

    def test_independent_handoffs_while_other_records_still_pending(self):
        page = self.client.get("/review/queue/train?offset=25&limit=3").json()
        self.assertEqual(page["total"], 32)
        self.assertEqual([item["queue_position"] for item in page["items"]], [26, 27, 28])
        for i, state in enumerate(("pending_review", "in_review", "needs_adjudication", "adjudicated")):
            identity = f"fixture-{i}"
            url = f"/review/next/train?state={state}"
            if i in (1, 2):
                self.assertEqual(self.client.post(url, json={"reviewer": "FIXTURE-0"}).status_code, 409)
            lease = self.client.post(url, json={"reviewer": identity}).json()
            self.assertEqual(lease["record_detail"]["id"], "train-0")
            self.assertEqual(lease["record_detail"]["blind_mode"], i < 2)
            body = self.body(lease, identity)
            body["unresolved_issues"] = []
            if i == 1:
                body["record"] = {**body["record"], "dialect": "msa"}
            response = self.client.post(self.url + "submit", json=body)
            self.assertEqual(response.status_code, 200)
            self.assertTrue(response.json()["reports_refreshed"])
        progress = self.client.get("/review/progress").json()["totals"]
        self.assertEqual((progress["unreviewed"], progress["approved_gold"]), (33, 1))
        _, events = review.history("train", self.rows["train-0"])
        self.assertEqual([e["decision"] for e in events], list(review.STEPS))

    def test_publication_failure_keeps_claim_and_report_failure_does_not_replay(self):
        claim = self.client.post("/review/next/train", json={"reviewer": "fixture"}).json()
        body = self.body(claim, "fixture")
        with patch.object(coordination, "publish", side_effect=FileExistsError):
            self.assertEqual(self.client.post(self.url + "submit", json=body).status_code, 409)
        self.assertEqual(review.history("train", self.rows["train-0"])[1], [])
        with (patch.object(routes, "sync_queues_and_report", side_effect=OSError),
              self.assertLogs(routes.__name__, level="ERROR")):
            result = self.client.post(self.url + "submit", json=body)
        self.assertEqual(result.status_code, 200)
        self.assertFalse(result.json()["reports_refreshed"])
        self.assertEqual(self.client.post(self.url + "submit", json=body).status_code, 409)
        path = self.dev / "decisions/train-0/1.json"
        saved = path.read_bytes()
        with self.assertRaises(FileExistsError):
            coordination.publish(path, "collision", exclusive=True)
        self.assertEqual(path.read_bytes(), saved)

    def test_release_renew_expiry_filters_and_protection(self):
        for endpoint in ("next/test", "records/test/x/claim", "records/test/x/release"):
            response = self.client.post("/review/" + endpoint, json={"reviewer": "fixture", **(
                {} if endpoint.startswith("next") else {"decision": "review_1"})})
            self.assertEqual(response.status_code, 403)
        self.assertEqual(self.client.post("/review/next/train", json={"reviewer": "codex"}).status_code, 422)
        lease = self.client.post("/review/next/train?search=train-31", json={"reviewer": "fixture"}).json()
        self.assertEqual(lease["record_detail"]["queue_position"], 32)
        base = "/review/records/train/train-31/"
        args = dict(reviewer="fixture", decision="review_1", claim_token=lease["claim_token"])
        self.assertEqual(self.client.post(base + "claim", json=args).status_code, 200)
        self.assertEqual(self.client.post(base + "release", json={**args, "reviewer": "wrong"}).status_code, 409)
        self.assertEqual(self.client.post(base + "release", json=args).status_code, 200)
        with patch.object(coordination, "LEASE_SECONDS", -1):
            old = self.client.post("/review/next/train?search=train-31", json={"reviewer": "fixture"}).json()
        new = self.client.post("/review/next/train?search=train-31", json={"reviewer": "fixture"}).json()
        self.assertNotEqual(old["claim_token"], new["claim_token"])
        self.assertEqual(self.client.post(base + "submit", json=self.body(old, "fixture")).status_code, 409)
        self.assertEqual(self.client.post(base + "release", json=args).status_code, 409)
        self.assertFalse((self.dev / "decisions").exists())
        self.assertEqual(self.client.post("/review/next/validation", json={"reviewer": "fixture"}).status_code, 200)
