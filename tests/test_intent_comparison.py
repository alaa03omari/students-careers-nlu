import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src.evaluation.compare_intents import (
    DESCRIPTIONS,
    LABELS,
    MODEL_FILES,
    OUTPUT_SCHEMA,
    RUN_NAME,
    SYSTEM_PROMPT,
    checkpoint_labels,
    evaluate_records,
    load_inputs,
    main,
    metrics,
    paired_results,
    parse_qwen,
)


def example(index, label=None):
    return SimpleNamespace(
        id=f"record-{index}", normalized_text=f"message {index}",
        intent=SimpleNamespace(value=label or LABELS[index % len(LABELS)]),
        split=SimpleNamespace(value="validation"),
    )


def config_for(labels):
    return {
        "id2label": {str(index): label for index, label in enumerate(labels)},
        "label2id": {label: index for index, label in enumerate(labels)},
    }


class IntentComparisonTests(unittest.TestCase):
    def test_checkpoint_mapping_uses_saved_order_and_checks_inverse_and_taxonomy(self):
        labels = list(reversed(LABELS))
        config = config_for(labels)
        mapping = checkpoint_labels(config)
        self.assertEqual(mapping[0], labels[0])
        self.assertEqual(mapping[11], labels[11])
        config["id2label"] = {int(key): value for key, value in config["id2label"].items()}
        self.assertEqual(checkpoint_labels(config), mapping)
        config["label2id"][labels[0]] = 1
        with self.assertRaisesRegex(ValueError, "not inverses"):
            checkpoint_labels(config)
        config = config_for(labels)
        config["id2label"]["0"] = "not_an_intent"
        with self.assertRaisesRegex(ValueError, "taxonomy"):
            checkpoint_labels(config)

    def test_prompt_and_schema_have_exactly_the_twelve_allowed_labels(self):
        self.assertEqual(set(DESCRIPTIONS), set(LABELS))
        self.assertEqual(set(OUTPUT_SCHEMA["properties"]["intent"]["enum"]), set(LABELS))
        self.assertTrue(all(label in SYSTEM_PROMPT for label in LABELS))
        self.assertEqual(parse_qwen('{"intent":"ask_salary"}'), "ask_salary")
        for value in (
            "not JSON", "{}", '{"intent": null}', '{"intent":"not_an_intent"}',
            '{"intent":"ask_salary","other":1}', '{"intent":"ask_salary","intent":"ask_salary"}',
            "[]", None,
        ):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_qwen(value)

    def test_failure_is_counted_in_accuracy_and_as_false_negative(self):
        records = [example(0, "ask_salary"), example(1, "ask_salary"), example(2, "ask_career_path")]
        predictions = iter(["bad", "ask_salary", "ask_salary"])
        results = evaluate_records(records, lambda unused: next(predictions))
        self.assertIsNone(results[0]["prediction"])
        self.assertEqual(results[0]["error"]["type"], "ValueError")
        score = metrics(results)
        self.assertEqual(score["failure_count"], 1)
        self.assertAlmostEqual(score["failure_rate"], 1 / 3)
        self.assertAlmostEqual(score["accuracy"], 1 / 3)
        self.assertEqual(score["per_intent_f1"]["ask_salary"], 0.5)
        self.assertEqual(score["per_intent_f1"]["ask_career_path"], 0.0)
        self.assertAlmostEqual(score["macro_f1"], 0.5 / 12)

    def test_same_251_inputs_and_order_required_for_both_systems(self):
        records = tuple(example(index) for index in range(251))
        first_seen, second_seen = [], []

        def first(text):
            first_seen.append(text)
            return "ask_salary"

        def second(text):
            second_seen.append(text)
            return "ask_salary"

        a = evaluate_records(records, first)
        b = evaluate_records(records, second)
        self.assertEqual(first_seen, second_seen)
        self.assertEqual(first_seen, [record.normalized_text for record in records])
        self.assertEqual(len(paired_results(records, a, b)), 251)
        with self.assertRaisesRegex(ValueError, "same validation records"):
            paired_results(records, a, list(reversed(b)))
        b[0]["gold"] = "ask_salary" if records[0].intent.value != "ask_salary" else "out_of_scope"
        with self.assertRaisesRegex(ValueError, "gold labels"):
            paired_results(records, a, b)

    def test_preflight_validates_hash_and_never_opens_holdout_or_runs_inference(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            checkpoint = root / "models" / "arabert" / "experimental_weak" / RUN_NAME / "intent" / "epoch-003"
            checkpoint.mkdir(parents=True)
            for name in MODEL_FILES:
                (checkpoint / name).write_text(
                    json.dumps(config_for(list(reversed(LABELS)))) if name == "config.json" else "fixture",
                    encoding="utf-8",
                )
            meta_path = root / "reports" / "arabert" / "experimental_weak" / RUN_NAME / "metadata.json"
            meta_path.parent.mkdir(parents=True)
            metadata = {
                "status": "completed", "metrics_scope": "experimental_weak_supervision",
                "dataset_sha256": {"validation.jsonl": "validation-hash"},
                "data_gate": {"manifest_sha256": "manifest-hash"},
                "task_counts": {"intent": {"validation": 251}},
                "tasks": {"intent": {"checkpoint": str(checkpoint)}},
                "config": {"max_length": 128},
            }
            meta_path.write_text(json.dumps(metadata), encoding="utf-8")
            data_info = {
                "input_sha256": {"validation.jsonl": "validation-hash", "provenance.jsonl": "provenance-hash"},
                "manifest_sha256": "manifest-hash",
                "counts": {"validation": {"count": 251}},
            }
            records = [example(index) for index in range(251)]
            original_open = Path.open

            def guard(path, *args, **kwargs):
                if path.name == "test.jsonl":
                    self.fail("Holdout must never be opened")
                return original_open(path, *args, **kwargs)

            with patch("src.evaluation.compare_intents.load_weak_candidate", return_value=(records, data_info)), patch.object(
                Path, "open", guard
            ), patch("src.evaluation.compare_intents._ollama_identity", side_effect=AssertionError("inference preflight")):
                loaded, info = load_inputs(root)
                self.assertEqual([row.id for row in loaded], [row.id for row in records])
                self.assertEqual(info["validation_sha256"], "validation-hash")
                self.assertEqual(info["checkpoint_id2label"][0], LABELS[-1])
                with patch("src.evaluation.compare_intents.load_inputs", return_value=(loaded, info)):
                    self.assertEqual(main(["--check-inputs"]), 0)
                metadata["dataset_sha256"]["validation.jsonl"] = "different"
                meta_path.write_text(json.dumps(metadata), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "Validation hash differs"):
                    load_inputs(root)


if __name__ == "__main__":
    unittest.main()
