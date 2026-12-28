"""Only synthetic fixtures. No live service, real records or model required."""
import json
import unittest
from unittest.mock import patch

from src.api.parser import parse
from src.evaluation.submission import checked, percent, category
from src.evaluation.unified_metrics import score_system


class SubmissionTests(unittest.TestCase):
    def test_parse_uses_local_measured_contract(self):
        result = dict(model="arabert", status="success", latency_ms=34.2, error=None,
                      prediction=dict(normalized_text="job", intent="ask_salary", slots=[
                          dict(name="job_title", value="job", start=0, end=3)]))
        with patch("src.api.parser.requests.Session") as session:
            client = session.return_value.__enter__.return_value
            response = client.post.return_value
            response.status_code = 200
            response.content = json.dumps(dict(normalized_text="job", results=[result]))
            parsed = parse("job", "arabert")
            self.assertEqual(parsed["latency_ms"], 34.2)
            self.assertEqual(parsed["slots"][0]["value"], "job")
            self.assertFalse(client.trust_env)
            self.assertFalse(client.post.call_args.kwargs["allow_redirects"])
            self.assertEqual(client.post.call_args.args[0], "http://127.0.0.1:8000/compare")
            with self.assertRaises(ValueError):
                parse("job", "qwen")
            result["prediction"]["slots"][0]["end"] = 4
            response.content = json.dumps(dict(normalized_text="job", results=[result]))
            with self.assertRaises(ValueError):
                parse("job", "arabert")

    def test_no_fabricated_fallback(self):
        with patch("src.api.parser.requests.Session") as session:
            with self.assertRaises(ValueError):
                parse("hello", "both")
            session.assert_not_called()
            response = session.return_value.__enter__.return_value.post.return_value
            response.status_code = 200
            response.content = json.dumps(dict(normalized_text="job", results=[
                dict(model="qwen", status="error", latency_ms=14, prediction=None,
                     error=dict(code="invalid_response", message="bad"))]))
            with self.assertRaisesRegex(RuntimeError, "invalid_response"):
                parse("job", "qwen")

    def test_latency_and_failure_denominators(self):
        weak = dict(intent="out_of_scope", slots=[])
        rows = [dict(system="arabert", status="success", prediction=weak, gold=weak,
                     latency_ms=i, error=None) for i in range(1, 21)]
        rows[18].update(status="failure", prediction=None, error=dict(kind="invalid_input"))
        scores = score_system(list(reversed(rows)), True)
        self.assertEqual(scores["latency_ms"], dict(p50=10.5, p95=19, includes_failures=True))
        self.assertEqual(scores["out_of_scope_recall"], .95)
        self.assertEqual(scores["full_message_accuracy"], .95)
        self.assertEqual(percent(scores["slot_f1"]), "N/A")

    def test_checksum_and_failure_group(self):
        from pathlib import Path
        with self.assertRaisesRegex(ValueError, "Source drift"):
            checked(Path(__file__).resolve(), "0"*64)
        self.assertEqual(category(dict(reasons=["prediction_failed"])), "Rejected output")
