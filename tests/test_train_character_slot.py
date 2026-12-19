import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from src.data.validate_dataset import DatasetRecord
from src.models.arabert_data import SLOT_LABELS, SLOT_TO_ID
from src.models.character_slot_model import CharacterSlotModel, build_character_vocabulary
from src.models.train_character_slot import (
    EXPERIMENT_LABEL,
    collate_records,
    encode_records,
    evaluate_validation,
    exact_entity_metrics,
    main,
    save_checkpoint,
    select_best,
    split_records,
)


def record(record_id, text, split, slots=None):
    return DatasetRecord.model_validate({
        "id": record_id,
        "text": text,
        "normalized_text": text,
        "language": "english",
        "intent": "ask_salary",
        "slots": slots or [],
        "split": split,
    })


def slot(text, start, end):
    return {"name": "major", "value": text[start:end], "start": start, "end": end}


class FakeTokenizer:
    is_fast = True
    padding_side = "right"

    def __init__(self, single_token=False):
        self.single_token = single_token
        self.calls = []

    def __call__(self, text, **kwargs):
        self.calls.append(kwargs)
        if self.single_token:
            offsets = [(0, len(text))]
        else:
            offsets = [(index, index + 1) for index, char in enumerate(text) if not char.isspace()]
        offsets = [(0, 0), *offsets, (0, 0)]
        return {
            "input_ids": [1] * len(offsets),
            "attention_mask": [1] * len(offsets),
            "offset_mapping": offsets,
            "special_tokens_mask": [1] + [0] * (len(offsets) - 2) + [1],
        }

    def pad(self, features, padding, return_tensors):
        width = max(len(feature["input_ids"]) for feature in features)
        rows = {}
        for key in ("input_ids", "attention_mask"):
            result = []
            for feature in features:
                pad = [0] * (width - len(feature[key]))
                result.append(pad + feature[key] if self.padding_side == "left" else feature[key] + pad)
            rows[key] = torch.tensor(result, dtype=torch.long)
        return rows

    def save_pretrained(self, path):
        (Path(path) / "tokenizer.json").write_text("{}", encoding="utf-8")


class FakeConfig:
    hidden_size = 768

    def save_pretrained(self, path):
        (Path(path) / "config.json").write_text('{"hidden_size": 768}', encoding="utf-8")


class FakeEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = FakeConfig()
        self.embedding = nn.Embedding(4, 768)

    def forward(self, input_ids, attention_mask):
        return SimpleNamespace(last_hidden_state=self.embedding(input_ids))


class CharacterTrainerTests(unittest.TestCase):
    def test_split_rejects_test_and_preserves_train_validation(self):
        train = record("train", "alpha", "train")
        validation = record("validation", "beta", "validation")
        self.assertEqual(split_records([validation, train]), ([train], [validation]))
        with self.assertRaisesRegex(ValueError, "Forbidden input split"):
            split_records([train, validation, record("forbidden", "gamma", "test")])

    def test_main_builds_vocabulary_from_train_only(self):
        train = record("train", "alpha", "train")
        validation = record("validation", "zulu", "validation")
        records = [train] * 1272 + [validation] * 251
        with tempfile.TemporaryDirectory() as directory:
            with patch("src.models.train_character_slot.ROOT", Path(directory)), patch(
                "src.models.train_character_slot.load_weak_candidate", return_value=(records, {})
            ), patch("src.models.train_character_slot.torch.cuda.is_available", return_value=True), patch(
                "src.models.train_character_slot._seed"
            ), patch(
                "src.models.train_character_slot.build_character_vocabulary",
                wraps=build_character_vocabulary,
            ) as build, patch(
                "src.models.train_character_slot.AutoTokenizer.from_pretrained",
                side_effect=RuntimeError("stop after vocabulary"),
            ):
                with self.assertRaisesRegex(RuntimeError, "stop after vocabulary"):
                    main(["--run-name", "synthetic-unit"])
            texts = build.call_args.args[0]
            self.assertEqual(texts, ["alpha"] * 1272)
            self.assertNotIn("z", build_character_vocabulary(texts))

    def test_token_and_character_limits_do_not_truncate(self):
        tokenizer = FakeTokenizer()
        self.assertEqual(len(encode_records([record("at-limit", "a" * 126, "train")], tokenizer)[0]["input_ids"]),
                         128)
        self.assertFalse(tokenizer.calls[0]["truncation"])
        self.assertTrue(tokenizer.calls[0]["return_offsets_mapping"])
        self.assertTrue(tokenizer.calls[0]["return_special_tokens_mask"])
        with self.assertRaisesRegex(ValueError, "128-token"):
            encode_records([record("too-many", "a" * 127, "train")], tokenizer)
        single = FakeTokenizer(single_token=True)
        self.assertEqual(len(encode_records([record("at-limit", "a" * 512, "train")], single)), 1)
        with self.assertRaisesRegex(ValueError, "512-character"):
            encode_records([record("too-long", "a" * 513, "train")], single)
        self.assertEqual(len(single.calls), 1)

    def test_padding_preserves_offsets_masks_and_real_whitespace(self):
        for side in ("left", "right"):
            tokenizer = FakeTokenizer()
            tokenizer.padding_side = side
            items = encode_records([record("long", "a bc", "train"), record("short", "a", "train")], tokenizer)
            batch = collate_records(items, tokenizer)
            self.assertEqual(batch["character_mask"].tolist(),
                             [[True, True, True, True], [True, False, False, False]])
            self.assertEqual(batch["labels"][1, 1:].tolist(), [-100, -100, -100])
            self.assertEqual(len(batch["offsets"][1]), batch["input_ids"].shape[1])
            expected = ([(0, 0)] * 3 + [(0, 1), (0, 0)] if side == "left"
                        else [(0, 0), (0, 1)] + [(0, 0)] * 3)
            self.assertEqual(batch["offsets"][1], expected)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_synthetic_cuda_head_backward_keeps_encoder_frozen(self):
        deterministic = torch.are_deterministic_algorithms_enabled()
        try:
            torch.use_deterministic_algorithms(True)
            text = "abc"
            tokenizer = FakeTokenizer()
            batch = collate_records(encode_records(
                [record("synthetic", text, "train", [slot(text, 0, 3)])], tokenizer
            ), tokenizer)
            model = CharacterSlotModel(FakeEncoder(), build_character_vocabulary([text])).to("cuda")
            model.train()
            logits, mask = model(
                batch["texts"], batch["input_ids"].cuda(), batch["attention_mask"].cuda(),
                batch["offsets"], batch["special_mask"],
            )
            self.assertTrue(torch.equal(mask.cpu(), batch["character_mask"]))
            loss = nn.functional.cross_entropy(logits.reshape(-1, 17), batch["labels"].cuda().reshape(-1))
            loss.backward()
            self.assertTrue(all(parameter.grad is None for parameter in model.encoder.parameters()))
            self.assertIsNotNone(model.head[0].weight.grad)
        finally:
            torch.use_deterministic_algorithms(deterministic)

    def test_exact_metrics_distinguish_same_text_at_different_offsets(self):
        text = "ab ab"
        gold = [[DatasetRecord.model_validate({
            "id": "v", "text": text, "normalized_text": text, "language": "english",
            "intent": "ask_salary", "split": "validation", "slots": [slot(text, 0, 2), slot(text, 3, 5)],
        }).slots[0]]]
        predictions = [[{"name": "major", "value": "ab", "start": 3, "end": 5}]]
        metrics = exact_entity_metrics(predictions, gold)
        self.assertEqual((metrics["true_positives"], metrics["false_positives"], metrics["false_negatives"]),
                         (0, 1, 1))
        self.assertEqual(metrics["f1"], 0.0)

    def test_validation_evaluation_uses_supplied_validation_records(self):
        class Predictor(nn.Module):
            def __init__(self):
                super().__init__()
                self.seen = []

            def forward(self, texts, input_ids, attention_mask, offsets, special_mask):
                self.seen.extend(texts)
                logits = torch.full((len(texts), max(map(len, texts)), len(SLOT_LABELS)), -10.0)
                mask = torch.zeros(logits.shape[:2], dtype=torch.bool)
                for index, text in enumerate(texts):
                    mask[index, :len(text)] = True
                    logits[index, 0, SLOT_TO_ID["B-major"]] = 10
                    logits[index, 1:len(text), SLOT_TO_ID["I-major"]] = 10
                return logits, mask

        validation = record("v", "abc", "validation", [slot("abc", 0, 3)])
        tokenizer = FakeTokenizer()
        batch = collate_records(encode_records([validation], tokenizer), tokenizer)
        predictor = Predictor()
        metrics = evaluate_validation(predictor, [batch], torch.device("cpu"))
        self.assertEqual(predictor.seen, ["abc"])
        self.assertEqual(metrics["f1"], 1.0)

    def test_best_checkpoint_uses_validation_f1_and_earliest_tie(self):
        model = nn.Linear(1, 1, bias=False)
        best = None
        for epoch, f1 in ((1, 0.4), (2, 0.7), (3, 0.7)):
            with torch.no_grad():
                model.weight.fill_(epoch)
            best = select_best(best, epoch, {"f1": f1}, model)
        self.assertEqual(best["epoch"], 2)
        self.assertEqual(best["state"]["weight"].item(), 2)
        with self.assertRaises(ValueError):
            select_best(best, 4, {"f1": float("nan")}, model)

    def test_checkpoint_round_trip_and_no_overwrite(self):
        vocabulary = build_character_vocabulary(["abc"])
        model = CharacterSlotModel(FakeEncoder(), vocabulary)
        metadata = {
            "format": "character_slot_experimental_weak_v1",
            "scope": EXPERIMENT_LABEL,
            "label_order": SLOT_LABELS,
            "seed": 42,
            "selected_epoch": 2,
            "provenance": {"dataset": "synthetic-fixture"},
        }
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "best"
            save_checkpoint(checkpoint, model, FakeTokenizer(), model.state_dict(), metadata)
            self.assertEqual(json.loads((checkpoint / "metadata.json").read_text(encoding="utf-8")), metadata)
            saved_vocab = json.loads((checkpoint / "character_vocabulary.json").read_text(encoding="utf-8"))
            self.assertEqual(saved_vocab, vocabulary)
            self.assertTrue((checkpoint / "config.json").is_file())
            self.assertTrue((checkpoint / "tokenizer.json").is_file())
            restored = CharacterSlotModel(FakeEncoder(), saved_vocab)
            state = torch.load(checkpoint / "character_model_state.pt", map_location="cpu", weights_only=True)
            restored.load_state_dict(state, strict=True)
            for key, expected in model.state_dict().items():
                self.assertTrue(torch.equal(state[key], expected), key)
            with self.assertRaises(FileExistsError):
                save_checkpoint(checkpoint, model, FakeTokenizer(), model.state_dict(), metadata)


if __name__ == "__main__":
    unittest.main()
