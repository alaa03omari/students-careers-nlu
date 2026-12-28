import json
import os
import re
import socket
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import requests
import torch
from fastapi.testclient import TestClient
from pydantic import ValidationError

from src.api.inference import (
    AraBertInference, InvalidInputError, ModelParser, decode_slots,
    decode_slots_orphan_i_as_o_experimental, slot_checkpoint_labels,
)
from src.api.main import app
from src.api.qwen import (
    OffsetDiagnostic, QwenErrorCategory, QwenInvalidResponse, QwenPrediction, QwenUnavailable,
    offset_error_diagnostic, parse_response, predict_qwen, validation_error_category,
)
from src.api.schemas import DISCLAIMER
from src.data.normalization import normalize_text
from src.evaluation.compare_intents import checkpoint_labels
from src.data.validate_dataset import SlotType
from src.models.arabert_data import INTENT_LABELS, SLOT_LABELS


def config_for(labels):
    return {
        "id2label": {str(index): label for index, label in enumerate(labels)},
        "label2id": {label: index for index, label in enumerate(labels)},
    }


class FakeTokenizer:
    is_fast = True

    def __init__(self, extra_tokens=0):
        self.extra_tokens = extra_tokens

    def __call__(self, text, return_tensors, truncation, return_offsets_mapping=False):
        assert return_tensors == "pt" and truncation is False
        offsets = [(0, 0)] + [match.span() for match in re.finditer(r"\S+", text)] + [(0, 0)]
        offsets += [(0, 0)] * self.extra_tokens
        result = {
            "input_ids": torch.ones((1, len(offsets)), dtype=torch.long),
            "attention_mask": torch.ones((1, len(offsets)), dtype=torch.long),
        }
        if return_offsets_mapping:
            result["offset_mapping"] = torch.tensor([offsets])
        return result


class FakeModel:
    def __init__(self, labels, predictions, token_model=False):
        self.labels = labels
        self.predictions = predictions
        self.token_model = token_model
        self.config = SimpleNamespace(to_dict=lambda: config_for(labels), max_position_embeddings=512)
        self.evaluated = False
        self.device = None

    def to(self, device):
        self.device = device
        return self

    def eval(self):
        self.evaluated = True
        return self

    def __call__(self, **inputs):
        if not torch.is_inference_mode_enabled():
            raise AssertionError("Inference mode was not enabled")
        count = inputs["input_ids"].shape[1]
        if self.token_model:
            logits = torch.zeros((1, count, len(self.labels)))
            for index in range(count):
                label = self.predictions[index] if index < len(self.predictions) else "O"
                logits[0, index, self.labels.index(label)] = 1
        else:
            logits = torch.zeros((1, len(self.labels)))
            logits[0, self.labels.index(self.predictions[0])] = 1
        return SimpleNamespace(logits=logits)


def service(slot_extra_tokens=0):
    intents = list(reversed(INTENT_LABELS))
    slots = list(reversed(SLOT_LABELS))
    return AraBertInference(
        "cpu", FakeTokenizer(), FakeTokenizer(slot_extra_tokens),
        FakeModel(intents, ["ask_salary"]),
        FakeModel(slots, ["O", "O", "O", "I-major", "I-major", "O"], token_model=True),
    )


class ApiTests(unittest.TestCase):
    def test_checkpoint_mappings_use_saved_order_and_reject_invalid_configs(self):
        for validator, labels in (
            (checkpoint_labels, INTENT_LABELS),
            (slot_checkpoint_labels, SLOT_LABELS),
        ):
            reversed_labels = list(reversed(labels))
            config = config_for(reversed_labels)
            self.assertEqual(validator(config)[0], reversed_labels[0])
            config["label2id"][reversed_labels[0]] = 1
            with self.assertRaises(ValueError):
                validator(config)
            config = config_for(reversed_labels)
            config["id2label"]["0"] = "invalid"
            with self.assertRaises(ValueError):
                validator(config)
            with self.assertRaises(ValueError):
                validator({})

    def test_bio_decoding_handles_orphans_transitions_and_subwords(self):
        text = "software engineering at Jordan"
        offsets = [(0, 0), (0, 4), (4, 8), (9, 20), (21, 23), (24, 30), (0, 0)]
        tags = ["O", "I-major", "I-major", "I-major", "O", "I-university", "O"]
        self.assertEqual(decode_slots(text, tags, offsets), [
            {"name": "major", "value": "software engineering", "start": 0, "end": 20},
            {"name": "university", "value": "Jordan", "start": 24, "end": 30},
        ])
        self.assertEqual(decode_slots("a b", ["B-major", "I-city"], [(0, 1), (2, 3)]), [
            {"name": "major", "value": "a", "start": 0, "end": 1},
            {"name": "city", "value": "b", "start": 2, "end": 3},
        ])
        with self.assertRaises(ValueError):
            decode_slots("a", ["B-major"], [(0, 2)])

    def test_experimental_orphan_policy_uses_original_bio_sequence(self):
        cases = [
            (["O", "I-major", "O"], []),
            (["B-city", "I-major", "O"], [
                {"name": "city", "value": "a", "start": 0, "end": 1},
            ]),
            (["B-city", "I-city", "I-major"], [
                {"name": "city", "value": "a b", "start": 0, "end": 3},
            ]),
            (["B-major", "I-major", "O"], [
                {"name": "major", "value": "a b", "start": 0, "end": 3},
            ]),
            (["B-major", "I-major", "I-major"], [
                {"name": "major", "value": "a b c", "start": 0, "end": 5},
            ]),
            (["O", "I-major", "I-major"], [
                {"name": "major", "value": "c", "start": 4, "end": 5},
            ]),
        ]
        offsets = [(0, 1), (2, 3), (4, 5)]
        for tags, expected in cases:
            with self.subTest(tags=tags):
                original_tags = tags.copy()
                self.assertEqual(decode_slots_orphan_i_as_o_experimental("a b c", tags, offsets), expected)
                self.assertEqual(tags, original_tags)

    def test_experimental_orphan_policy_ignores_special_tokens_and_padding(self):
        offsets = [(0, 0), (0, 1), (0, 0), (2, 3), (0, 0), (0, 0)]
        tags = ["I-city", "B-major", "O", "I-major", "I-city", "I-city"]
        self.assertEqual(decode_slots_orphan_i_as_o_experimental("a b", tags, offsets), [
            {"name": "major", "value": "a b", "start": 0, "end": 3},
        ])
        self.assertEqual(decode_slots_orphan_i_as_o_experimental(
            "a", ["B-major", "I-major", "O"], [(0, 0), (0, 1), (0, 0)],
        ), [])

    def test_experimental_orphan_policy_preserves_attached_conjunction_boundary(self):
        text = "وDigital"
        offsets = [(0, 1), (1, 4), (4, 8)]
        tags = ["O", "B-major", "I-major"]
        expected = [{"name": "major", "value": "Digital", "start": 1, "end": 8}]
        self.assertEqual(decode_slots_orphan_i_as_o_experimental(text, tags, offsets), expected)
        self.assertEqual(decode_slots(text, tags, offsets), expected)

    def test_experimental_policy_does_not_change_default_and_checks_inputs(self):
        tags = ["O", "I-major"]
        offsets = [(0, 1), (2, 3)]
        self.assertEqual(decode_slots("a b", tags, offsets), [
            {"name": "major", "value": "b", "start": 2, "end": 3},
        ])
        self.assertEqual(decode_slots_orphan_i_as_o_experimental("a b", tags, offsets), [])
        for invalid_tags, invalid_offsets in (
            (["O"], []),
            (["B-major"], [(0, 2)]),
            (["invalid"], [(0, 1)]),
        ):
            with self.subTest(tags=invalid_tags, offsets=invalid_offsets):
                with self.assertRaises(ValueError):
                    decode_slots_orphan_i_as_o_experimental("a", invalid_tags, invalid_offsets)

    def test_normalization_and_offsets_use_normalized_text(self):
        result = service().predict("  أَحمد   يريد  هندسة البرمجيات  ")
        self.assertEqual(result["normalized_text"], "احمد يريد هندسة البرمجيات")
        self.assertEqual(result["intent"], "ask_salary")
        slot = result["slots"][0]
        self.assertEqual(slot, {"name": "major", "value": "هندسة البرمجيات", "start": 10, "end": 25})
        self.assertEqual(result["normalized_text"][slot["start"]:slot["end"]], slot["value"])

    def test_both_token_limits_and_empty_after_normalization(self):
        model = service()
        with self.assertRaises(InvalidInputError):
            model.predict("ـ")
        model.predict(" ".join(["a"] * 126))
        with self.assertRaises(InvalidInputError):
            model.predict(" ".join(["a"] * 127))
        with self.assertRaises(InvalidInputError):
            service(slot_extra_tokens=1).predict(" ".join(["a"] * 126))

    def test_startup_loads_once_with_local_models_and_eval(self):
        model = service()
        with tempfile.TemporaryDirectory() as directory:
            intent_path = Path(directory) / "intent"
            slot_path = Path(directory) / "slot"
            intent_path.mkdir()
            slot_path.mkdir()
            with patch("src.api.inference.AutoTokenizer.from_pretrained", side_effect=[
                model.intent_tokenizer, model.slot_tokenizer,
            ]) as tokenizers, patch(
                "src.api.inference.AutoModelForSequenceClassification.from_pretrained",
                return_value=model.intent_model,
            ) as intent_loader, patch(
                "src.api.inference.AutoModelForTokenClassification.from_pretrained",
                return_value=model.slot_model,
            ) as slot_loader:
                loaded = AraBertInference.load("cpu", intent_path, slot_path)
                self.assertEqual(loaded.device, "cpu")
                self.assertEqual(tokenizers.call_count, 2)
                self.assertEqual(intent_loader.call_count, 1)
                self.assertEqual(slot_loader.call_count, 1)
                self.assertTrue(all(call.kwargs["local_files_only"] for call in tokenizers.call_args_list))
                self.assertTrue(intent_loader.call_args.kwargs["local_files_only"])
                self.assertTrue(slot_loader.call_args.kwargs["local_files_only"])
                self.assertTrue(model.intent_model.evaluated and model.slot_model.evaluated)
                self.assertEqual(model.intent_model.device, "cpu")
                self.assertEqual(model.slot_model.device, "cpu")
            with self.assertRaises(FileNotFoundError):
                AraBertInference.load("cpu", intent_path / "missing", slot_path)
            model.slot_model.config.to_dict = lambda: config_for(["O"])
            with patch("src.api.inference.AutoTokenizer.from_pretrained", side_effect=[
                model.intent_tokenizer, model.slot_tokenizer,
            ]), patch(
                "src.api.inference.AutoModelForSequenceClassification.from_pretrained",
                return_value=model.intent_model,
            ), patch(
                "src.api.inference.AutoModelForTokenClassification.from_pretrained",
                return_value=model.slot_model,
            ):
                with self.assertRaisesRegex(ValueError, "BIO taxonomy"):
                    AraBertInference.load("cpu", intent_path, slot_path)
        with patch("src.api.inference.torch.cuda.is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "CUDA"):
                AraBertInference.load("cuda")
        with self.assertRaisesRegex(ValueError, "Device"):
            AraBertInference.load("auto")

    def test_endpoints_lifespan_validation_and_private_errors(self):
        model = service()
        with patch("src.api.main.AraBertInference.load", return_value=model) as loader:
            with TestClient(app) as client:
                self.assertEqual(client.get("/health").json(), {
                    "status": "ready", "device": "cpu", "disclaimer": DISCLAIMER,
                })
                response = client.post("/predict", json={"text": "أحمد يريد هندسة البرمجيات"})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()["disclaimer"], DISCLAIMER)
                self.assertEqual(response.json()["slots"][0]["value"], "هندسة البرمجيات")
                for payload in ({}, {"text": ""}, {"text": "  "}, {"text": "ـ"}, {"text": 1},
                                {"text": "ok", "extra": 1}, {"text": " ".join(["a"] * 127)}):
                    with self.subTest(payload=payload):
                        self.assertEqual(client.post("/predict", json=payload).status_code, 422)
                with patch.object(model, "predict", side_effect=RuntimeError("private message")):
                    with self.assertLogs("src.api.main", level="ERROR") as logs:
                        failed = client.post("/predict", json={"text": "private message"})
                    self.assertEqual(failed.status_code, 500)
                    self.assertNotIn("private message", failed.text + str(logs.output))
            loader.assert_called_once_with("cpu")

    def test_startup_failure_and_unready_endpoints(self):
        with patch("src.api.main.AraBertInference.load", side_effect=FileNotFoundError("missing checkpoint")):
            with TestClient(app) as degraded:
                self.assertEqual(degraded.get("/health").json()["status"], "degraded")
                self.assertEqual(degraded.post("/predict", json={"text":"hello"}).status_code, 503)
                failed = degraded.post("/analyze", json={"text":"hello", "model":"arabert"})
                self.assertEqual(failed.json()["results"][0]["error"], "asset_unavailable")
        client = TestClient(app)
        self.addCleanup(client.close)
        self.assertEqual(client.get("/health").status_code, 503)
        self.assertEqual(client.post("/predict", json={"text": "hello"}).status_code, 503)

    def test_qwen_strict_json_taxonomy_and_offsets(self):
        text = "🎓 هندسة البرمجيات"
        valid = {
            "intent": "ask_major_courses",
            "slots": [{"name": "major", "value": "هندسة البرمجيات"}],
        }
        result = parse_response(json.dumps(valid, ensure_ascii=False), text)
        self.assertEqual(result.slots[0].value, text[2:17])
        self.assertEqual((result.slots[0].start, result.slots[0].end), (2, 17))
        invalid = [
            "not json",
            '{"intent":"ask_salary","intent":"ask_salary","slots":[]}',
            json.dumps({**valid, "intent": "unknown"}),
            json.dumps({**valid, "slots": [{**valid["slots"][0], "name": "unknown"}]}),
            json.dumps({**valid, "slots": [{**valid["slots"][0], "value": "invented"}]}),
            json.dumps({**valid, "slots": [{**valid["slots"][0], "start": 1}]}),
            json.dumps({**valid, "slots": [{**valid["slots"][0], "start": True}]}),
            json.dumps({"intent": "ask_salary"}),
            json.dumps({**valid, "extra": 1}),
        ]
        for content in invalid:
            with self.subTest(content=content), self.assertRaises(QwenInvalidResponse):
                parse_response(content, text)

    def test_qwen_local_request_and_failure_are_explicit(self):
        content = '{"intent":"ask_salary","slots":[]}'
        response = SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"done": True, "message": {"content": content}})
        with patch("src.api.qwen.requests.post", return_value=response) as post:
            result = predict_qwen("salary")
            self.assertEqual(result["intent"], "ask_salary")
            self.assertEqual(result["slots"], [])
            request = post.call_args.kwargs
            self.assertEqual(request["json"]["model"], "qwen3.5:4b")
            self.assertEqual(json.loads(request["json"]["messages"][1]["content"]), {"text": "salary"})
            self.assertGreater(request["timeout"], 0)
            schema = request["json"]["format"]
            self.assertEqual(set(schema["$defs"]["IntentType"]["enum"]), set(INTENT_LABELS))
            self.assertEqual(set(schema["$defs"]["SlotType"]["enum"]), {slot.value for slot in SlotType})
            self.assertEqual(set(schema["$defs"]["QwenRawSlot"]["properties"]), {"name", "value"})
        with patch("src.api.qwen.requests.post", side_effect=requests.Timeout):
            with self.assertRaises(QwenUnavailable):
                predict_qwen("salary")
        incomplete = SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {"done": True, "done_reason": "length", "message": {"content": content}},
        )
        with patch("src.api.qwen.requests.post", return_value=incomplete):
            with self.assertRaises(QwenInvalidResponse):
                predict_qwen("salary")

    def test_qwen_validation_failure_categories(self):
        text = "private salary"
        valid = {"intent": "ask_salary", "slots": [{"name": "major", "value": "salary"}]}
        cases = [
            ("not json", "invalid_json"),
            ('{"intent":"ask_salary","intent":"ask_salary","slots":[]}', "invalid_json"),
            (json.dumps({"intent": "ask_salary"}), "missing_or_invalid_fields"),
            (json.dumps({**valid, "intent": "invalid"}), "invalid_intent"),
            (json.dumps({**valid, "slots": [{"name": "invalid", "value": "salary"}]}), "invalid_slot_schema"),
            (json.dumps({**valid, "slots": [{"name": "major", "value": "invented"}]}), "invalid_slot_value"),
            (json.dumps({**valid, "slots": [{"name": "major", "value": "salary", "start": 0}]}), "invalid_slot_schema"),
        ]
        for content, category in cases:
            with self.subTest(category=category), self.assertRaises(QwenInvalidResponse) as caught:
                parse_response(content, text)
            self.assertEqual(caught.exception.category.value, category)
            self.assertNotIn(text, str(caught.exception))

    def test_qwen_alignment_rejects_absent_ambiguous_and_duplicate_values(self):
        cases = [
            ("private salary", [{"name": "major", "value": "invented"}], "invalid_slot_value"),
            ("private salary", [{"name": "major", "value": "   "}], "invalid_slot_value"),
            ("salary salary", [{"name": "major", "value": "salary"}], "ambiguous_slot_value"),
            ("banana", [{"name": "major", "value": "ana"}], "ambiguous_slot_value"),
            ("salary", [{"name": "major", "value": "salary"}] * 2, "duplicate_slot_prediction"),
        ]
        for text, slots, category in cases:
            with self.subTest(category=category), self.assertRaises(QwenInvalidResponse) as caught:
                parse_response(json.dumps({"intent": "ask_salary", "slots": slots}), text)
            self.assertEqual(caught.exception.category.value, category)
            self.assertNotIn(text, str(caught.exception))
            self.assertIsNone(caught.exception.offset_diagnostic)

    def test_qwen_alignment_uses_normalized_text_and_python_unicode_offsets(self):
        text = normalize_text("🎓  أَريدُ هندسة البرمجيات")
        payload = {"intent": "ask_major_courses", "slots": [{"name": "major", "value": "هندسة البرمجيات"}]}
        prediction = parse_response(json.dumps(payload, ensure_ascii=False), text)
        slot = prediction.slots[0]
        self.assertEqual(slot.start, text.index(slot.value))
        self.assertEqual(slot.end, slot.start + len(slot.value))
        self.assertEqual((slot.start, slot.end), (7, 22))
        self.assertEqual(text[slot.start:slot.end], slot.value)
        payload["slots"][0]["value"] = "أَريدُ"
        with self.assertRaises(QwenInvalidResponse) as caught:
            parse_response(json.dumps(payload, ensure_ascii=False), text)
        self.assertEqual(caught.exception.category, QwenErrorCategory.INVALID_SLOT_VALUE)

    def test_qwen_offset_diagnostics_are_specific_and_private(self):
        english = "private salary salary"
        arabic = "🎓 هندسة هندسة"
        cases = [
            (english, "salary", "secret start", 14, "invalid_offset_type", None, 14),
            (english, "salary", True, 14, "invalid_offset_type", None, 14),
            (english, "salary", 8, "secret end", "invalid_offset_type", 8, None),
            (english, "salary", -1, 14, "negative_offset", -1, 14),
            (english, "salary", 0, -1, "negative_offset", 0, -1),
            (english, "salary", 0, 0, "empty_or_reversed_range", 0, 0),
            (english, "salary", 14, 8, "empty_or_reversed_range", 14, 8),
            (english, "salary", 8, len(english) + 1, "offset_out_of_bounds", 8, len(english) + 1),
            (english, "salary", 0, 6, "substring_mismatch", 0, 6),
            (arabic, "هندسة", 3, 8, "substring_mismatch", 3, 8),
        ]
        for text, value, start, end, reason, expected_start, expected_end in cases:
            payload = {"intent": "ask_salary", "slots": [
                {"name": "major", "value": value, "start": start, "end": end},
            ]}
            with self.subTest(reason=reason, start=start, end=end), self.assertRaises(ValidationError) as caught:
                QwenPrediction.model_validate(payload, context={"normalized_text": text})
            self.assertEqual(validation_error_category(caught.exception), QwenErrorCategory.INVALID_OFFSETS)
            diagnostic = offset_error_diagnostic(caught.exception, payload, text).model_dump(mode="json", exclude_none=True)
            self.assertEqual(diagnostic["reason"], reason)
            self.assertEqual(diagnostic["slot_type"], "major")
            self.assertEqual(diagnostic["normalized_text_length"], len(text))
            self.assertEqual(diagnostic.get("start"), expected_start)
            self.assertEqual(diagnostic.get("end"), expected_end)
            self.assertNotIn(text, json.dumps(diagnostic, ensure_ascii=False))
            self.assertNotIn(value, json.dumps(diagnostic, ensure_ascii=False))
            self.assertNotIn("secret", json.dumps(diagnostic, ensure_ascii=False))

        valid = {"intent": "ask_salary", "slots": [
            {"name": "major", "value": "salary", "start": 15, "end": 21},
            {"name": "major", "value": "salary", "start": 8, "end": 14},
        ]}
        self.assertEqual(len(QwenPrediction.model_validate(valid, context={"normalized_text": english}).slots), 2)
        valid["slots"][1]["start"] = 9
        with self.assertRaises(ValidationError) as caught:
            QwenPrediction.model_validate(valid, context={"normalized_text": english})
        self.assertEqual(offset_error_diagnostic(caught.exception, valid, english).start, 9)

        valid_arabic = {"intent": "ask_salary", "slots": [
            {"name": "major", "value": "هندسة", "start": 2, "end": 7},
        ]}
        self.assertEqual(QwenPrediction.model_validate(valid_arabic, context={"normalized_text": arabic}).slots[0].start, 2)

    def test_offset_diagnostic_rejects_untrusted_metadata(self):
        valid = {"reason": "substring_mismatch", "slot_type": "major", "start": 1, "end": 2,
                 "normalized_text_length": 5}
        for invalid in (
            {**valid, "slot_type": "private value"},
            {**valid, "start": True},
            {**valid, "extra": "private response"},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValidationError):
                OffsetDiagnostic.model_validate(invalid)

    def test_compare_does_not_expose_alignment_error(self):
        private_text = "private salary salary"
        content = json.dumps({
            "intent": "ask_salary",
            "slots": [{"name": "major", "value": "salary"}],
        })
        response = SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {"done": True, "message": {"content": content}},
        )
        with patch("src.api.main.AraBertInference.load", return_value=service()), patch(
            "src.api.qwen.requests.post", return_value=response,
        ), TestClient(app) as client:
            result = client.post("/compare", json={"text": private_text, "model": "qwen"})
        self.assertEqual(result.status_code, 200)
        item = result.json()["results"][0]
        self.assertEqual(item["status"], "error")
        self.assertEqual(item["error"], {
            "code": "invalid_response", "message": "Qwen returned an invalid prediction",
        })
        self.assertNotIn(private_text, json.dumps(item["error"]))
        self.assertNotIn("offset_diagnostic", json.dumps(item))

    def test_compare_returns_aligned_qwen_slots_after_normalization(self):
        content = json.dumps({
            "intent": "ask_major_courses", "slots": [{"name": "major", "value": "هندسة"}],
        }, ensure_ascii=False)
        response = SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {"done": True, "message": {"content": content}},
        )
        with patch("src.api.main.AraBertInference.load", return_value=service()), patch(
            "src.api.qwen.requests.post", return_value=response,
        ), TestClient(app) as client:
            result = client.post("/compare", json={"text": "🎓 أَريد هندسة", "model": "qwen"})
        self.assertEqual(result.status_code, 200)
        data = result.json()
        item = data["results"][0]
        self.assertEqual(item["status"], "success")
        slot = item["prediction"]["slots"][0]
        self.assertEqual(slot["value"], data["normalized_text"][slot["start"]:slot["end"]])
        self.assertEqual((slot["start"], slot["end"]), (7, 12))

    def test_qwen_request_and_envelope_failure_categories(self):
        cases = [
            (requests.Timeout("private"), QwenErrorCategory.REQUEST_TIMEOUT),
            (requests.ConnectionError("private"), QwenErrorCategory.CONNECTION_ERROR),
            (requests.HTTPError("private"), QwenErrorCategory.UNKNOWN_ERROR),
        ]
        for exc, category in cases:
            with self.subTest(category=category), patch("src.api.qwen.requests.post", side_effect=exc):
                with self.assertRaises(QwenUnavailable) as caught:
                    predict_qwen("private")
                self.assertEqual(caught.exception.category, category)
                self.assertNotIn("private", str(caught.exception))
        invalid = SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"done": False})
        with patch("src.api.qwen.requests.post", return_value=invalid):
            with self.assertRaises(QwenInvalidResponse) as caught:
                predict_qwen("private")
            self.assertEqual(caught.exception.category, QwenErrorCategory.INVALID_RESPONSE_ENVELOPE)
        invalid_json = SimpleNamespace(raise_for_status=lambda: None, json=Mock(side_effect=ValueError("private")))
        with patch("src.api.qwen.requests.post", return_value=invalid_json):
            with self.assertRaises(QwenInvalidResponse) as caught:
                predict_qwen("private")
            self.assertEqual(caught.exception.category, QwenErrorCategory.INVALID_JSON)

    def test_compare_same_normalized_input_and_partial_failure(self):
        model = service()
        with patch("src.api.main.AraBertInference.load", return_value=model), patch.object(
            model, "predict", wraps=model.predict
        ) as arabert, patch(
            "src.api.inference.predict_qwen", side_effect=QwenInvalidResponse("private response")
        ) as qwen, TestClient(app) as client:
            response = client.post("/compare", json={"text": "  أَحمد   يريد  هندسة البرمجيات  ", "model": "both"})
            self.assertEqual(response.status_code, 200)
            data = response.json()
            normalized = "احمد يريد هندسة البرمجيات"
            self.assertEqual(data["normalized_text"], normalized)
            self.assertEqual(data["disclaimer"], DISCLAIMER)
            arabert.assert_called_once_with(normalized)
            qwen.assert_called_once_with(normalized)
            first, second = data["results"]
            self.assertEqual((first["model"], first["status"]), ("arabert", "success"))
            self.assertEqual(first["prediction"]["intent"], "ask_salary")
            self.assertIsNone(first["error"])
            self.assertEqual((second["model"], second["status"]), ("qwen", "error"))
            self.assertEqual(second["error"]["code"], "invalid_response")
            self.assertIsNone(second["prediction"])
            self.assertNotIn("private response", response.text)
            self.assertTrue(all(result["latency_ms"] >= 0 for result in data["results"]))
            self.assertEqual(client.post("/compare", json={"text": "ـ", "model": "both"}).status_code, 422)
            self.assertEqual(client.post("/compare", json={"text": "hello", "model": "unknown"}).status_code, 422)

    def test_compare_single_model_dispatch_and_qwen_unavailable(self):
        model = service()
        with patch("src.api.main.AraBertInference.load", return_value=model), patch(
            "src.api.inference.predict_qwen", side_effect=QwenUnavailable("offline")
        ) as qwen, TestClient(app) as client:
            response = client.post("/compare", json={"text": "hello", "model": "arabert"})
            self.assertEqual(response.json()["results"][0]["status"], "success")
            qwen.assert_not_called()
            response = client.post("/compare", json={"text": "hello", "model": "qwen"})
            self.assertEqual(response.json()["results"][0]["error"]["code"], "unavailable")

    def test_shared_parser_normalizes_both_models(self):
        model = service()
        parser = ModelParser(model)
        with patch.object(model, "predict", return_value={"intent": "ask_salary"}) as arabert, patch(
            "src.api.inference.predict_qwen", return_value={"intent": "ask_salary"}
        ) as qwen:
            parser.parse("  أَحمد  ", "arabert")
            parser.parse("  أَحمد  ", "qwen")
            arabert.assert_called_once_with("احمد")
            qwen.assert_called_once_with("احمد")
            with self.assertRaises(InvalidInputError):
                parser.parse("ـ", "qwen")

    def test_compare_both_successes_are_independent(self):
        model = service()
        qwen_result = QwenPrediction.model_validate(
            {"intent": "ask_major_courses", "slots": [
                {"name": "major", "value": "هندسة", "start": 0, "end": 5},
            ]},
            context={"normalized_text": "هندسة"},
        )
        with patch("src.api.main.AraBertInference.load", return_value=model), patch(
            "src.api.inference.predict_qwen",
            return_value={"normalized_text": "هندسة", **qwen_result.model_dump(mode="json")},
        ), TestClient(app) as client:
            response = client.post("/compare", json={"text": "هندسة", "model": "both"})
            self.assertEqual(response.status_code, 200)
            results = response.json()["results"]
            self.assertEqual([(item["model"], item["status"]) for item in results], [
                ("arabert", "success"), ("qwen", "success"),
            ])
            self.assertEqual(results[1]["prediction"]["slots"][0]["value"], "هندسة")


@unittest.skipUnless(os.environ.get("ARABERT_LOCAL_SMOKE") == "1", "Optional local checkpoint smoke test")
class LocalCheckpointSmokeTest(unittest.TestCase):
    def test_local_checkpoints_serve_without_network(self):
        connect = socket.socket.connect

        def allow_loopback(sock, address):
            if isinstance(address, tuple) and address[0] in {"127.0.0.1", "::1"}:
                return connect(sock, address)
            raise AssertionError("External network access is forbidden")

        with patch.dict(os.environ, {"ARABERT_DEVICE": "cpu"}), patch(
            "socket.socket.connect", new=allow_loopback
        ), TestClient(app) as client:
            self.assertEqual(client.get("/health").status_code, 200)
            response = client.post("/predict", json={"text": "software engineering salary"})
            self.assertEqual(response.status_code, 200)
            result = response.json()
            self.assertIn(result["intent"], INTENT_LABELS)
            for slot in result["slots"]:
                self.assertEqual(result["normalized_text"][slot["start"]:slot["end"]], slot["value"])


if __name__ == "__main__":
    unittest.main()
