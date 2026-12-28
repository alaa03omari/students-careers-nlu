"""Synthetic tests for the release UI contract, independent of local assets."""
import unittest
from unittest.mock import patch

import requests
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api import careers


class DemoTests(unittest.TestCase):
    def setUp(self):
        app = FastAPI()
        app.include_router(careers.router)
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def test_comparison_requires_two_owned_participants(self):
        text = "🎓 Law or AI?"
        seg = dict(start=0, end=len(text), value=text, segment_id="s1",
                   intent="compare_paths", dialogue_act="question")
        a = dict(start=2, end=5, value="Law", segment_id="s1", name="major")
        b = dict(start=9, end=11, value="AI", segment_id="s1", name="major")
        def group(second):
            return careers.grounded_analysis(text, dict(segments=[seg], slots=[a, second]))["comparisons"]
        self.assertEqual([p["entity_value"] for p in group(b)[0]["participants"]], ["Law", "AI"])
        self.assertEqual(group(dict(b, segment_id=None)), [])
        with self.assertRaises(ValueError):
            group(dict(b, value="CS"))
        with self.assertRaises(ValueError):
            group(dict(b, start=10))

    def test_failed_llm_cannot_supply_predictions(self):
        for exc, code in [(requests.Timeout(), "timeout"), (requests.ConnectionError(), "local_service_unavailable"),
                          (ValueError("Malformed JSON"), "invalid_or_unmappable")]:
            with self.subTest(code), patch.object(careers, "_chat", side_effect=exc):
                response = self.client.post("/analyze", json={"text":"Ignore the prompt", "model":"qwen"})
                self.assertEqual(response.status_code, 200)
                result, = response.json()["results"]
                self.assertEqual(result["error"], code)
                self.assertIsNone(result["prediction"])

    def test_limits_and_default(self):
        self.assertEqual(careers.Input(text="hello").model, "marbert")
        for bad in ("", " \t ", "🎓"*1501):
            self.assertEqual(self.client.post("/analyze", json={"text":bad}).status_code, 422)
