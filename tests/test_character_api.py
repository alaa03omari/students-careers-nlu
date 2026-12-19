import copy
import json
import os
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from fastapi.testclient import TestClient
from torch import nn
from transformers import AutoModel, BertConfig, BertTokenizerFast

from src.api.inference import (
    CHARACTER_ARCHITECTURE, CHARACTER_CHECKPOINT_ENV, AraBertInference, InvalidInputError,
    load_character_checkpoint, validate_character_metadata,
)
from src.api.main import app
from src.api.schemas import DISCLAIMER
from src.models.arabert_data import INTENT_LABELS, SLOT_LABELS, SLOT_TO_ID
from src.models.character_slot_model import CharacterSlotModel, build_character_vocabulary


def metadata():
    return {
        "format": "character_slot_experimental_weak_v1",
        "scope": "EXPERIMENTAL / WEAK-LABEL; NOT A HUMAN-VERIFIED BENCHMARK",
        "metrics_scope": "experimental_weak_supervision",
        "selection_split": "validation",
        "selection_metric": "exact_character_entity_f1",
        "selected_epoch": 1,
        "validation_metrics": {
            "precision": 0.5, "recall": 0.5, "f1": 0.5,
            "true_positives": 1, "false_positives": 1, "false_negatives": 1,
        },
        "train_count": 1, "validation_count": 1, "seed": 42, "epochs": 1,
        "batch_size": 4, "learning_rate": 0.001, "device": "cuda", "device_name": "fixture",
        "encoder_model": "aubmindlab/bert-base-arabertv02",
        "encoder_revision": "016fb9d6768f522a59c6e0d2d5d5d43a4e1bff60",
        "encoder_frozen": True, "label_order": SLOT_LABELS, "architecture": dict(CHARACTER_ARCHITECTURE),
        "provenance": {
            "scope": "experimental_weak_supervision", "dataset": "synthetic-fixture",
            "manifest_sha256": "0" * 64,
            "input_sha256": {name: "0" * 64 for name in ("train.jsonl", "validation.jsonl", "provenance.jsonl")},
            "counts": {
                split: {
                    "count": 1, "human_approved_recorded_or_legacy": 0, "unreviewed": 1,
                    "ai_generated": 1, "legacy_origin_unknown": 0, "placeholder_reviewer_identity": 0,
                }
                for split in ("train", "validation")
            },
            "limitations": ["Synthetic fixture"],
        },
        "preprocessing": "Project normalized_text; character offsets are Python code points.",
    }


def create_checkpoint(path):
    vocabulary_file = path / "vocab.txt"
    vocabulary_file.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\n", encoding="utf-8")
    tokenizer = BertTokenizerFast(vocab_file=str(vocabulary_file), do_lower_case=False)
    tokenizer.save_pretrained(path)
    config = BertConfig(vocab_size=5, hidden_size=768, num_hidden_layers=1,
                        num_attention_heads=12, intermediate_size=32, max_position_embeddings=128)
    config.save_pretrained(path)
    vocabulary = build_character_vocabulary(["abc"])
    model = CharacterSlotModel(AutoModel.from_config(config), vocabulary)
    torch.save(model.state_dict(), path / "character_model_state.pt")
    (path / "character_vocabulary.json").write_text(json.dumps(vocabulary), encoding="utf-8")
    (path / "metadata.json").write_text(json.dumps(metadata()), encoding="utf-8")
    return model


def label_config(labels):
    return {
        "id2label": {str(index): label for index, label in enumerate(labels)},
        "label2id": {label: index for index, label in enumerate(labels)},
    }


class FixtureTokenizer:
    is_fast = True

    def __init__(self, extra_tokens=0):
        self.extra_tokens = extra_tokens
        self.calls = []

    def __call__(self, text, **kwargs):
        self.calls.append(kwargs)
        offsets = [(0, 0)] + [match.span() for match in re.finditer(r"\S+", text)] + [(0, 0)]
        offsets += [(0, 0)] * self.extra_tokens
        special = [1] + [0] * (len(offsets) - 2 - self.extra_tokens) + [1] * (1 + self.extra_tokens)
        result = {
            "input_ids": torch.ones((1, len(offsets)), dtype=torch.long),
            "attention_mask": torch.tensor(
                [[1] * (len(offsets) - self.extra_tokens) + [0] * self.extra_tokens], dtype=torch.long
            ),
        }
        if kwargs.get("return_offsets_mapping"):
            result["offset_mapping"] = torch.tensor([offsets], dtype=torch.long)
        if kwargs.get("return_special_tokens_mask"):
            result["special_tokens_mask"] = torch.tensor([special], dtype=torch.long)
        return result


class FixtureIntent:
    def __init__(self):
        self.config = SimpleNamespace(max_position_embeddings=512, to_dict=lambda: label_config(INTENT_LABELS))
        self.evaluated = False

    def __call__(self, **inputs):
        if not torch.is_inference_mode_enabled():
            raise AssertionError("Inference mode required")
        logits = torch.zeros((1, len(INTENT_LABELS)))
        logits[0, INTENT_LABELS.index("ask_salary")] = 1
        return SimpleNamespace(logits=logits)

    def to(self, device):
        return self

    def eval(self):
        self.evaluated = True
        return self


class FixtureEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=768, max_position_embeddings=512)
        self.embedding = nn.Embedding(2, 768)

    def forward(self, input_ids, attention_mask):
        return SimpleNamespace(last_hidden_state=self.embedding(input_ids))


class ScriptedHead(nn.Module):
    def __init__(self, labels):
        super().__init__()
        self.labels = labels

    def forward(self, features):
        logits = torch.full((*features.shape[:2], len(SLOT_LABELS)), -10.0, device=features.device)
        logits[:, :, 0] = 10
        for index, label in enumerate(self.labels):
            logits[0, index, 0] = -10
            logits[0, index, SLOT_TO_ID[label]] = 10
        return logits


def character_service(labels, extra_tokens=0):
    tokenizer = FixtureTokenizer(extra_tokens)
    encoder = FixtureEncoder()
    model = CharacterSlotModel(encoder, build_character_vocabulary(["وقطاع software engineer a"]))
    model.head = nn.Sequential(ScriptedHead(labels))
    model.eval()
    return AraBertInference("cpu", FixtureTokenizer(), tokenizer, FixtureIntent(), model, character_slot=True)


class CharacterApiTests(unittest.TestCase):
    def test_strict_checkpoint_load_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            original = create_checkpoint(path)
            with patch("src.api.inference.AutoModel.from_pretrained") as download:
                tokenizer, loaded = load_character_checkpoint(path)
            download.assert_not_called()
            self.assertTrue(tokenizer.is_fast)
            self.assertEqual(dict(loaded.vocabulary), dict(original.vocabulary))
            self.assertEqual(set(loaded.state_dict()), set(original.state_dict()))
            for key, tensor in original.state_dict().items():
                self.assertTrue(torch.equal(loaded.state_dict()[key], tensor), key)
            self.assertFalse(loaded.encoder.training)
            self.assertTrue(all(not parameter.requires_grad for parameter in loaded.encoder.parameters()))

    def test_invalid_metadata_is_rejected(self):
        changes = [
            ("format", "other"), ("encoder_frozen", False), ("label_order", list(reversed(SLOT_LABELS))),
            ("selected_epoch", True), ("epochs", 0), ("learning_rate", float("nan")),
            ("architecture", {**CHARACTER_ARCHITECTURE, "feature_size": 816}),
            ("validation_metrics", {"f1": 0.5}), ("provenance", {}),
        ]
        for key, value in changes:
            item = copy.deepcopy(metadata())
            item[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_character_metadata(item)
        item = metadata()
        del item["seed"]
        with self.assertRaises(ValueError):
            validate_character_metadata(item)
        item = copy.deepcopy(metadata())
        item["validation_metrics"]["f1"] = 0.9
        with self.assertRaisesRegex(ValueError, "do not match"):
            validate_character_metadata(item)

    def test_missing_duplicate_and_bad_state_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            model = create_checkpoint(path)
            metadata_file = path / "metadata.json"
            original_metadata = metadata_file.read_text(encoding="utf-8")
            metadata_file.write_text('{"format": "x", "format": "y"}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                load_character_checkpoint(path)
            metadata_file.write_text(original_metadata, encoding="utf-8")
            asset = path / "special_tokens_map.json"
            content = asset.read_bytes()
            asset.unlink()
            with self.assertRaisesRegex(FileNotFoundError, "asset missing"):
                load_character_checkpoint(path)
            asset.write_bytes(content)
            vocabulary = path / "character_vocabulary.json"
            original_vocabulary = vocabulary.read_text(encoding="utf-8")
            vocabulary.write_text('{"<PAD>": 0, "<UNK>": 0}', encoding="utf-8")
            with self.assertRaises(ValueError):
                load_character_checkpoint(path)
            vocabulary.write_text(original_vocabulary, encoding="utf-8")
            tokens = path / "vocab.txt"
            original_tokens = tokens.read_text(encoding="utf-8")
            tokens.write_text(original_tokens + "tampered\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "vocabulary is inconsistent"):
                load_character_checkpoint(path)
            tokens.write_text(original_tokens, encoding="utf-8")
            state_path = path / "character_model_state.pt"
            cases = [
                {key: value for key, value in model.state_dict().items() if key != "head.0.weight"},
                {**model.state_dict(), "head.0.weight": torch.zeros((1, 1))},
                {**model.state_dict(), "head.0.weight": torch.full((128, 817), float("nan"))},
                {**model.state_dict(), "head.0.weight": torch.zeros((128, 817), dtype=torch.float64)},
            ]
            for state in cases:
                torch.save(state, state_path)
                with self.subTest(keys=len(state)), self.assertRaises(ValueError):
                    load_character_checkpoint(path)

    def test_legacy_default_and_explicit_character_opt_in(self):
        intent = FixtureIntent()
        legacy = SimpleNamespace(
            config=SimpleNamespace(max_position_embeddings=512, to_dict=lambda: label_config(SLOT_LABELS)),
            to=lambda device: None, eval=lambda: None,
        )
        character = character_service([])
        with tempfile.TemporaryDirectory() as directory:
            intent_path, slot_path, character_path = (Path(directory) / name for name in ("intent", "slot", "char"))
            for path in (intent_path, slot_path, character_path):
                path.mkdir()
            with patch.dict(os.environ, {}, clear=True), patch(
                "src.api.inference.AutoTokenizer.from_pretrained", side_effect=[FixtureTokenizer(), FixtureTokenizer()]
            ), patch("src.api.inference.AutoModelForSequenceClassification.from_pretrained", return_value=intent), patch(
                "src.api.inference.AutoModelForTokenClassification.from_pretrained", return_value=legacy
            ) as legacy_load, patch("src.api.inference.load_character_checkpoint") as character_load:
                loaded = AraBertInference.load("cpu", intent_path, slot_path)
                self.assertFalse(loaded.character_slot)
                legacy_load.assert_called_once()
                character_load.assert_not_called()
            with patch.dict(os.environ, {CHARACTER_CHECKPOINT_ENV: str(character_path)}), patch(
                "src.api.inference.AutoTokenizer.from_pretrained", return_value=FixtureTokenizer()
            ), patch("src.api.inference.AutoModelForSequenceClassification.from_pretrained", return_value=intent), patch(
                "src.api.inference.AutoModelForTokenClassification.from_pretrained"
            ) as legacy_load, patch(
                "src.api.inference.load_character_checkpoint",
                return_value=(character.slot_tokenizer, character.slot_model),
            ) as character_load:
                loaded = AraBertInference.load("cpu", intent_path, slot_path / "missing")
                self.assertTrue(loaded.character_slot)
                character_load.assert_called_once_with(str(character_path))
                legacy_load.assert_not_called()
                self.assertFalse(loaded.slot_model.encoder.training)
            with patch.dict(os.environ, {CHARACTER_CHECKPOINT_ENV: str(character_path)}), patch(
                "src.api.inference.AutoTokenizer.from_pretrained", return_value=FixtureTokenizer()
            ), patch("src.api.inference.AutoModelForSequenceClassification.from_pretrained", return_value=intent), patch(
                "src.api.inference.AutoModelForTokenClassification.from_pretrained"
            ) as legacy_load, patch(
                "src.api.inference.load_character_checkpoint", side_effect=ValueError("invalid checkpoint")
            ):
                with self.assertRaisesRegex(ValueError, "invalid checkpoint"):
                    AraBertInference.load("cpu", intent_path, slot_path)
                legacy_load.assert_not_called()
            with patch.dict(os.environ, {CHARACTER_CHECKPOINT_ENV: ""}):
                with self.assertRaisesRegex(ValueError, CHARACTER_CHECKPOINT_ENV):
                    AraBertInference.load("cpu", intent_path, slot_path)
            with patch.dict(os.environ, {CHARACTER_CHECKPOINT_ENV: str(character_path / "missing")}), patch(
                "src.api.inference.AutoModelForTokenClassification.from_pretrained"
            ) as legacy_load:
                with self.assertRaises(FileNotFoundError):
                    AraBertInference.load("cpu", intent_path, slot_path)
                legacy_load.assert_not_called()

    def test_arabic_clitic_exact_offsets_and_api_schema(self):
        text = "وقطاع"
        model = character_service(["O", "B-industry"] + ["I-industry"] * 3)
        attention = []
        hook = model.slot_model.encoder.register_forward_pre_hook(
            lambda module, args, kwargs: attention.append(kwargs["attention_mask"].cpu().tolist()), with_kwargs=True
        )
        try:
            with patch("src.api.main.AraBertInference.load", return_value=model), TestClient(app) as client:
                response = client.post("/predict", json={"text": text})
        finally:
            hook.remove()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {
            "normalized_text": text, "intent": "ask_salary",
            "slots": [{"name": "industry", "value": "قطاع", "start": 1, "end": 5}],
            "disclaimer": DISCLAIMER,
        })
        self.assertEqual(model.slot_tokenizer.calls[0]["truncation"], False)
        self.assertTrue(model.slot_tokenizer.calls[0]["return_offsets_mapping"])
        self.assertTrue(model.slot_tokenizer.calls[0]["return_special_tokens_mask"])
        self.assertEqual(attention, [[[1, 1, 1]]])

    def test_english_multiword_slot_and_uncovered_space(self):
        text = "software engineer"
        model = character_service(["B-job_title"] + ["I-job_title"] * (len(text) - 1))
        features = []
        hook = model.slot_model.head.register_forward_pre_hook(
            lambda module, args: features.append(args[0].detach().cpu())
        )
        try:
            result = model.predict(text)
        finally:
            hook.remove()
        self.assertEqual(result["slots"], [{"name": "job_title", "value": text, "start": 0, "end": len(text)}])
        self.assertEqual(features[0][0, 8, -1].item(), 0)
        self.assertEqual(features[0][0, 9, -1].item(), 1)

    def test_unknown_character_uses_unk_and_exact_unicode_offsets(self):
        model = character_service(["O", "B-major"])
        captured = []
        hook = model.slot_model.character_embedding.register_forward_pre_hook(
            lambda module, args: captured.append(args[0].detach().cpu().tolist())
        )
        try:
            result = model.predict("a🎓")
        finally:
            hook.remove()
        self.assertEqual(captured[0][0][1], 1)
        self.assertEqual(result["slots"], [{"name": "major", "value": "🎓", "start": 1, "end": 2}])

    def test_character_and_physical_token_limits(self):
        with patch("src.api.inference.decode_character_logits", return_value=[[]]):
            model = character_service([])
            self.assertEqual(model.predict("a" * 512)["slots"], [])
            with self.assertRaisesRegex(InvalidInputError, "512-character"):
                model.predict("a" * 513)
            self.assertEqual(len(model.slot_tokenizer.calls), 1)
            character_service([], extra_tokens=125).predict("a")
            with self.assertRaisesRegex(InvalidInputError, "128-token"):
                character_service([], extra_tokens=126).predict("a")


@unittest.skipUnless(os.environ.get("ARABERT_CHARACTER_LOCAL_SMOKE") == "1", "Optional local character checkpoint smoke test")
class LocalCharacterCheckpointSmokeTest(unittest.TestCase):
    def test_real_checkpoint_serves_synthetic_requests(self):
        checkpoint = Path(__file__).resolve().parents[1] / "models" / "arabert" / "experimental_weak" / (
            "character-weak-seed42-20261219-01"
        ) / "best"
        with patch.dict(os.environ, {
            CHARACTER_CHECKPOINT_ENV: str(checkpoint), "ARABERT_DEVICE": "cuda", "HF_HUB_OFFLINE": "1",
        }), TestClient(app) as client:
            self.assertEqual(client.get("/health").json()["device"], "cuda")
            for text in ("وقطاع", "software engineer", "salary 🎓"):
                response = client.post("/predict", json={"text": text})
                self.assertEqual(response.status_code, 200, response.text)
                result = response.json()
                self.assertEqual(set(result), {"normalized_text", "intent", "slots", "disclaimer"})
                self.assertEqual(result["disclaimer"], DISCLAIMER)
                for slot in result["slots"]:
                    self.assertEqual(result["normalized_text"][slot["start"]:slot["end"]], slot["value"])


if __name__ == "__main__":
    unittest.main()
