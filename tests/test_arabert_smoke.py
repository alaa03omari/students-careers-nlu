"""Small synthetic CPU-only tests; no pretrained model or network is used."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.data.validate_dataset import DatasetRecord
from src.models.arabert_data import INTENT_LABELS, SLOT_LABELS, SLOT_TO_ID, encode_record
from src.models.train_arabert import _encoded_records, _seed, _train_task, main


@unittest.skipUnless(
    importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"),
    "Optional training dependencies are not installed",
)
class AraBertSmokeTests(unittest.TestCase):
    def test_explicit_weak_mode_labels_outputs_and_keeps_test_isolated(self):
        import torch
        from transformers import (
            AutoModelForSequenceClassification, AutoModelForTokenClassification, AutoTokenizer,
            BertConfig, BertForSequenceClassification, BertForTokenClassification, BertTokenizerFast,
        )

        old_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, old_threads)
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            vocab = root / "vocab.txt"
            vocab.write_text(
                "\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]",
                           "software", "engi", "##neering"]) + "\n", encoding="utf-8"
            )
            tokenizer = BertTokenizerFast(vocab_file=str(vocab))
            base = {
                "text": "software engineering", "normalized_text": "software engineering",
                "language": "english", "intent": "ask_salary",
                "slots": [{"name": "major", "value": "software engineering", "start": 0, "end": 20}],
            }
            records = [
                DatasetRecord.model_validate({**base, "id": "train", "split": "train"}),
                DatasetRecord.model_validate({
                    **base, "id": "crossing", "split": "train",
                    "slots": [{"name": "major", "value": "soft", "start": 0, "end": 4}],
                }),
                DatasetRecord.model_validate({**base, "id": "validation", "split": "validation"}),
            ]
            weak_info = {"scope": "experimental_weak_supervision", "input_sha256": {"train.jsonl": "hash"}}

            def make_model(model_class, **kwargs):
                return model_class(BertConfig(
                    vocab_size=len(tokenizer), hidden_size=16, num_hidden_layers=1,
                    num_attention_heads=2, intermediate_size=32, max_position_embeddings=32,
                    num_labels=kwargs["num_labels"], id2label=kwargs["id2label"],
                    label2id=kwargs["label2id"],
                ))

            original_open = Path.open

            def guarded_open(path, *args, **kwargs):
                if path.name == "test.jsonl":
                    self.fail("Experimental training must never read the test dataset")
                return original_open(path, *args, **kwargs)

            args = [
                "--experimental-weak-labels", "--exclude-unalignable-slots", "--run-name", "weak",
                "--device", "cpu", "--epochs", "1", "--batch-size", "1", "--max-length", "16",
                "--local-files-only",
            ]
            with patch("src.models.train_arabert.ROOT", root), patch(
                "src.models.train_arabert.load_weak_candidate", return_value=(records, weak_info)
            ), patch("src.models.train_arabert.load_approved", side_effect=AssertionError("canonical loader used")), patch(
                "socket.socket.connect", side_effect=AssertionError("network access is forbidden")
            ), patch.object(Path, "open", guarded_open), patch.object(
                AutoTokenizer, "from_pretrained", return_value=tokenizer
            ), patch.object(
                AutoModelForSequenceClassification, "from_pretrained",
                side_effect=lambda *unused, **kwargs: make_model(BertForSequenceClassification, **kwargs),
            ), patch.object(
                AutoModelForTokenClassification, "from_pretrained",
                side_effect=lambda *unused, **kwargs: make_model(BertForTokenClassification, **kwargs),
            ):
                self.assertEqual(main(args), 0)
                with self.assertRaises(FileExistsError):
                    main(args)
            report_dir = root / "reports" / "arabert" / "experimental_weak" / "weak"
            metadata = json.loads((report_dir / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["status"], "completed")
            self.assertEqual(metadata["metrics_scope"], "experimental_weak_supervision")
            self.assertEqual(metadata["task_counts"]["intent"]["train"], 2)
            self.assertEqual(metadata["task_counts"]["slot"]["train"], 1)
            self.assertEqual(metadata["slot_alignment_exclusions"]["train"][0]["id"], "crossing")
            for task in ("intent", "slot"):
                entry = json.loads((report_dir / f"{task}_training.jsonl").read_text(encoding="utf-8"))
                self.assertEqual(entry["metrics_scope"], "experimental_weak_supervision")
                self.assertEqual(entry["device"], "cpu")
                self.assertTrue(Path(entry["checkpoint"], "model.safetensors").exists())

    def test_real_fast_tokenizer_and_seeded_training(self):
        import torch
        from transformers import (
            BertConfig,
            BertForSequenceClassification,
            BertForTokenClassification,
            BertTokenizerFast,
        )

        old_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, old_threads)
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as directory, patch(
            "socket.socket.connect", side_effect=AssertionError("network access is forbidden")
        ):
            root = Path(directory)
            vocab = root / "vocab.txt"
            vocab.write_text(
                "\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]",
                           "software", "engi", "##neering", "salary"]) + "\n",
                encoding="utf-8",
            )
            tokenizer = BertTokenizerFast(vocab_file=str(vocab), do_lower_case=True)
            record = DatasetRecord.model_validate({
                "id": "synthetic",
                "text": "software engineering",
                "normalized_text": "software engineering",
                "language": "english",
                "intent": "ask_salary",
                "slots": [{"name": "major", "value": "software engineering",
                           "start": 0, "end": 20}],
                "split": "train",
            })
            _, labels = encode_record(record, tokenizer, 16)
            self.assertEqual(labels, [
                -100, SLOT_TO_ID["B-major"], SLOT_TO_ID["I-major"],
                SLOT_TO_ID["I-major"], -100,
            ])
            config = {
                "seed": 42, "device": "cpu", "batch_size": 2, "learning_rate": 0.001,
                "weight_decay": 0.0, "max_grad_norm": 1.0, "epochs": 1,
            }
            for task, model_class, label_count in (
                ("intent", BertForSequenceClassification, len(INTENT_LABELS)),
                ("slot", BertForTokenClassification, len(SLOT_LABELS)),
            ):
                items = _encoded_records([record, record], tokenizer, 16, task)
                states = []
                scores = []
                for run in (1, 2):
                    _seed(config["seed"], torch)
                    model = model_class(BertConfig(
                        vocab_size=len(tokenizer), hidden_size=16, num_hidden_layers=1,
                        num_attention_heads=2, intermediate_size=32, max_position_embeddings=32,
                        num_labels=label_count,
                    ))
                    best = _train_task(
                        model, tokenizer, items, items[:1], task, config,
                        root / f"{task}-{run}", root / f"{task}-{run}.jsonl", torch,
                    )
                    states.append({key: value.detach().clone() for key, value in model.state_dict().items()})
                    scores.append(best["metrics"])
                    self.assertTrue(Path(best["checkpoint"], "model.safetensors").exists())
                    self.assertTrue(Path(best["checkpoint"], "training_state.pt").exists())
                self.assertEqual(scores[0], scores[1])
                self.assertTrue(all(torch.equal(states[0][key], states[1][key]) for key in states[0]))

    def test_complete_pipeline_with_synthetic_data_and_local_models(self):
        import torch
        from transformers import (
            AutoModelForSequenceClassification,
            AutoModelForTokenClassification,
            AutoTokenizer,
            BertConfig,
            BertForSequenceClassification,
            BertForTokenClassification,
            BertTokenizerFast,
        )

        old_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, old_threads)
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            vocab = root / "vocab.txt"
            vocab.write_text(
                "\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]",
                           "software", "engi", "##neering"]) + "\n",
                encoding="utf-8",
            )
            tokenizer = BertTokenizerFast(vocab_file=str(vocab))
            base = {
                "text": "software engineering", "normalized_text": "software engineering",
                "language": "english", "intent": "ask_salary",
                "slots": [{"name": "major", "value": "software engineering",
                           "start": 0, "end": 20}],
            }
            records = [
                DatasetRecord.model_validate({**base, "id": "train", "split": "train"}),
                DatasetRecord.model_validate({**base, "id": "validation", "split": "validation"}),
            ]

            def make_model(model_class, **kwargs):
                return model_class(BertConfig(
                    vocab_size=len(tokenizer), hidden_size=16, num_hidden_layers=1,
                    num_attention_heads=2, intermediate_size=32, max_position_embeddings=32,
                    num_labels=kwargs["num_labels"], id2label=kwargs["id2label"],
                    label2id=kwargs["label2id"],
                ))

            with patch("src.models.train_arabert.ROOT", root), patch(
                "src.models.train_arabert.load_approved", return_value=(records, "synthetic-hash")
            ), patch("src.models.train_arabert.readiness", return_value={"ready": True}), patch(
                "socket.socket.connect", side_effect=AssertionError("network access is forbidden")
            ), patch.object(AutoTokenizer, "from_pretrained", return_value=tokenizer), patch.object(
                AutoModelForSequenceClassification, "from_pretrained",
                side_effect=lambda *args, **kwargs: make_model(BertForSequenceClassification, **kwargs),
            ), patch.object(
                AutoModelForTokenClassification, "from_pretrained",
                side_effect=lambda *args, **kwargs: make_model(BertForTokenClassification, **kwargs),
            ):
                result = main([
                    "--run-name", "synthetic", "--device", "cpu", "--epochs", "1",
                    "--batch-size", "1", "--max-length", "16", "--local-files-only",
                ])
            self.assertEqual(result, 0)
            report_dir = root / "reports" / "arabert" / "synthetic"
            metadata = json.loads((report_dir / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["status"], "completed")
            self.assertEqual(set(metadata["tasks"]), {"intent", "slot"})
            for task in ("intent", "slot"):
                self.assertTrue((report_dir / f"{task}_training.jsonl").exists())
                self.assertTrue(Path(metadata["tasks"][task]["checkpoint"], "model.safetensors").exists())


if __name__ == "__main__":
    unittest.main()
