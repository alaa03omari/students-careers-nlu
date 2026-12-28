import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from src.api.evidence import MANIFEST_PATH, PREDICTIONS_PATH, REPORT_PATH, load_evidence
from src.api.main import app
from src.data.v2_normalization import UnsupportedNormalizationRuntime
from src.evaluation.compare_intents import LABELS


class PresentationApiTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_project_slots_preserves_original_codepoint_offsets(self):
        text = "  أَدرس  🎓 هندسة  "
        normalized = "ادرس 🎓 هندسة"
        start = normalized.index("هندسة")
        response = self.client.post("/project-slots", json={
            "text": text,
            "normalized_text": normalized,
            "slots": [{"name": "major", "value": "هندسة", "start": start, "end": start + 5}],
        })
        self.assertEqual(response.status_code, 200)
        original_start = text.index("هندسة")
        self.assertEqual(response.json(), {
            "slots": [{"start": original_start, "end": original_start + 5, "value": "هندسة"}],
        })

    def test_mapping_refuses_different_normalization_and_invalid_spans(self):
        payload = {
            "text": "a\x1cb",
            "normalized_text": "a b",
            "slots": [{"name": "city", "value": "a", "start": 0, "end": 1}],
        }
        response = self.client.post("/project-slots", json=payload)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"slots": [None]})
        payload["slots"][0]["value"] = "b"
        self.assertEqual(self.client.post("/project-slots", json=payload).status_code, 422)
        payload["normalized_text"] = "unrelated"
        self.assertEqual(self.client.post("/project-slots", json=payload).status_code, 422)

    def test_mapping_runtime_failure_is_explicit(self):
        with patch("src.api.projections.normalize_with_offsets", side_effect=UnsupportedNormalizationRuntime):
            response = self.client.post("/project-slots", json={
                "text": "city", "normalized_text": "city",
                "slots": [{"name": "city", "value": "city", "start": 0, "end": 4}],
            })
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["detail"], "Original-text offset mapping is unavailable")

    def test_evidence_requires_a_matching_manifest_and_derives_precision_recall(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            support = {label: int(label in {"compare_paths", "out_of_scope"}) for label in LABELS}
            manifest = {
                "status": "PROVISIONAL_WEAK_LABELS_NOT_APPROVED_FOR_TRAINING",
                "distributions": {
                    "train": {"count": 2, "intent": {"compare_paths": 2}, "language": {"arabizi": 2}},
                    "validation": {"count": 2, "intent": support, "language": {"arabizi": 2}},
                    "test": {"count": 1, "intent": {"out_of_scope": 1}, "language": {"arabizi": 1}},
                },
            }
            manifest_bytes = json.dumps(manifest).encode()
            system = {
                "accuracy": 0.5,
                "slot_counts": {"true_positives": 2, "false_positives": 1, "false_negatives": 2},
                "slot_f1": 4 / 7,
                "full_message_accuracy": 0,
                "out_of_scope_recall": 0,
                "failure_count": 0,
                "latency_ms": {"p50": 4, "p95": 7, "includes_failures": True},
                "support_by_intent": support,
                "latency_scope": "intent_and_slots",
            }
            report = {
                "status": "completed", "metrics_scope": "experimental_weak_supervision", "record_count": 2, "device": "cpu",
                "validation": {
                    "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
                    "validation_sha256": "example",
                    "validation_provenance": {"count": 2, "unreviewed": 2, "ai_generated": 2},
                    "record_ids": ["one", "two"],
                },
                "systems": {"arabert": system, "qwen_zero_shot": system},
            }
            predictions = []
            for name in ("arabert", "qwen_zero_shot"):
                for record_id, gold_intent, predicted_intent, predicted_slots, latency in (
                    ("one", "compare_paths", "compare_paths", ["x", "y", "z"], 1),
                    ("two", "out_of_scope", "compare_paths", [], 7),
                ):
                    predictions.append({
                        "system": name, "id": record_id, "status": "success", "error": None,
                        "gold": {"intent": gold_intent, "slots": [{"name": "major", "value": v} for v in ("x", "y")]},
                        "prediction": {"intent": predicted_intent, "slots": [{"name": "major", "value": v} for v in predicted_slots]},
                        "latency_ms": latency,
                    })
            prediction_bytes = "".join(json.dumps(row) + "\n" for row in predictions).encode()
            for path, content in ((MANIFEST_PATH, manifest_bytes), (REPORT_PATH, json.dumps(report).encode())):
                target = root / path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content)
            (root / PREDICTIONS_PATH).write_bytes(prediction_bytes)
            result = load_evidence(root)
            self.assertEqual(result["systems"]["arabert"]["slot_precision"], 2 / 3)
            self.assertEqual(result["systems"]["arabert"]["slot_recall"], 0.5)
            self.assertEqual(result["distributions"]["test"]["count"], 1)
            (root / PREDICTIONS_PATH).write_bytes(prediction_bytes.replace(b'"latency_ms": 7', b'"latency_ms": 8'))
            with self.assertRaisesRegex(ValueError, "metric"):
                load_evidence(root)
            (root / PREDICTIONS_PATH).write_bytes(prediction_bytes)
            (root / MANIFEST_PATH).write_bytes(manifest_bytes + b" ")
            with self.assertRaisesRegex(ValueError, "manifest"):
                load_evidence(root)

    def test_evidence_endpoint_reports_missing_data(self):
        with patch("src.api.main.load_evidence", side_effect=FileNotFoundError("private path")):
            response = self.client.get("/evaluation")
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json(), {"detail": "Recorded evaluation evidence is unavailable"})


if __name__ == "__main__":
    unittest.main()
