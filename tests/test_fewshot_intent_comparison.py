import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import requests

from src.evaluation.compare_fewshot_intents import (
    FEW_SHOT_EXAMPLES,
    FEW_SHOT_SYSTEM_PROMPT,
    TRACK,
    FewShotAPIError,
    FewShotMalformedResponse,
    few_shot_metrics,
    load_few_shot_inputs,
    main,
    predict_few_shot,
    prompt_messages,
    select_examples,
    training_provenance,
)
from src.evaluation.compare_intents import LABELS, OUTPUT_SCHEMA, evaluate_records
from src.models.arabert_data import ROOT
from src.models.arabert_weak_data import CANDIDATE_DIRECTORY


def record(record_id, intent, text, split="train"):
    return SimpleNamespace(
        id=record_id, normalized_text=text, intent=SimpleNamespace(value=intent),
        split=SimpleNamespace(value=split), language=SimpleNamespace(value="english"),
    )


def demonstrations():
    return [
        record(record_id, intent, f"training example {index}")
        for index, (record_id, intent) in enumerate(FEW_SHOT_EXAMPLES)
    ]


def response(content='{"intent":"ask_salary"}', **envelope):
    result = Mock()
    result.json.return_value = {"done": True, "message": {"content": content}, **envelope}
    return result


class FewShotIntentComparisonTests(unittest.TestCase):
    def test_selects_fixed_training_records_and_rejects_leakage(self):
        examples = demonstrations()
        validation = [record("validation-1", "ask_salary", "validation text", "validation")]
        self.assertEqual(select_examples(examples, validation), tuple(examples))
        with self.assertRaisesRegex(ValueError, "missing or changed"):
            select_examples(examples[:-1], validation)
        examples[0].split.value = "validation"
        with self.assertRaisesRegex(ValueError, "missing or changed"):
            select_examples(examples, validation)
        examples[0].split.value = "test"
        with self.assertRaisesRegex(ValueError, "missing or changed"):
            select_examples(examples, validation)
        examples[0].split.value = "train"
        examples[0].intent.value = "ask_salary"
        with self.assertRaisesRegex(ValueError, "missing or changed"):
            select_examples(examples, validation)
        examples[0].intent.value = FEW_SHOT_EXAMPLES[0][1]
        validation[0].normalized_text = examples[0].normalized_text.upper()
        with self.assertRaisesRegex(ValueError, "overlaps validation"):
            select_examples(examples, validation)
        validation[0].normalized_text = "different text"
        validation[0].id = examples[0].id
        with self.assertRaisesRegex(ValueError, "overlaps validation"):
            select_examples(examples, validation)

    def test_preflight_checks_hashes_before_selecting_demonstrations(self):
        examples = demonstrations()
        validation = [record("validation-1", "ask_salary", "validation text", "validation")]
        info = {
            "manifest_sha256": "manifest", "validation_sha256": "validation",
            "provenance_sha256": "provenance", "record_ids": ["validation-1"],
        }
        data_info = {
            "manifest_sha256": "manifest",
            "input_sha256": {
                "train.jsonl": "train", "validation.jsonl": "validation", "provenance.jsonl": "provenance",
            },
        }
        with patch("src.evaluation.compare_fewshot_intents.load_inputs", return_value=(validation, info)), patch(
            "src.evaluation.compare_fewshot_intents.load_weak_candidate",
            return_value=(examples + validation, data_info),
        ), patch("src.evaluation.compare_fewshot_intents.training_provenance", return_value={}):
            _, _, selected, train_hash, _ = load_few_shot_inputs()
            self.assertEqual(selected, tuple(examples))
            self.assertEqual(train_hash, "train")
            data_info["input_sha256"]["validation.jsonl"] = "changed"
            with self.assertRaisesRegex(RuntimeError, "changed"):
                load_few_shot_inputs()

    def test_remediation_preflight_uses_subset_and_original_provenance(self):
        examples = demonstrations()
        validation = [record("validation-1", "ask_salary", "validation text", "validation")]
        excluded = [
            record("excluded-1", "ask_salary", "excluded one", "validation"),
            record("excluded-2", "ask_salary", "excluded two", "validation"),
        ]
        info = {
            "manifest_sha256": "manifest", "validation_sha256": "derived",
            "original_validation_sha256": "original", "provenance_sha256": "provenance",
            "quarantined_ids": [item.id for item in excluded], "record_ids": ["validation-1"],
        }
        data_info = {
            "manifest_sha256": "manifest",
            "input_sha256": {
                "train.jsonl": "train", "validation.jsonl": "original", "provenance.jsonl": "provenance",
            },
        }
        with patch("src.evaluation.compare_fewshot_intents.load_inputs", return_value=(validation, info)) as load, patch(
            "src.evaluation.compare_fewshot_intents.load_weak_candidate",
            return_value=(examples + excluded + validation, data_info),
        ), patch("src.evaluation.compare_fewshot_intents.training_provenance", return_value={}):
            selected, returned_info, _, train_hash, _ = load_few_shot_inputs(use_remediation=True)
            self.assertEqual(selected, validation)
            self.assertEqual(returned_info["validation_sha256"], "derived")
            self.assertEqual(train_hash, "train")
            load.assert_called_once_with(ROOT, use_remediation=True)
            data_info["input_sha256"]["validation.jsonl"] = "changed"
            with self.assertRaisesRegex(RuntimeError, "changed"):
                load_few_shot_inputs(use_remediation=True)

    def test_check_inputs_flag_reports_both_validation_fingerprints(self):
        info = {
            "validation_sha256": "derived", "validation_count": 249,
            "original_validation_sha256": "original", "original_validation_count": 251,
            "remediation_status": "REVIEW REMEDIATION CANDIDATE - NOT APPROVED DATA",
            "validation_limitations": [
                "Experimental derived weak-label validation subset, not an independent validation set.",
            ],
        }
        with patch("src.evaluation.compare_fewshot_intents.load_few_shot_inputs",
                   return_value=((), info, (), "train", {})) as load, patch(
            "src.evaluation.compare_fewshot_intents._ollama_identity", side_effect=AssertionError("network")
        ), patch("builtins.print") as output:
            self.assertEqual(main(["--check-inputs", "--use-remediation"]), 0)
            load.assert_called_once_with(use_remediation=True)
            summary = json.loads(output.call_args.args[0])
            self.assertEqual((summary["validation_count"], summary["original_validation_count"]), (249, 251))
            self.assertEqual((summary["validation_sha256"], summary["original_validation_sha256"]), ("derived", "original"))
            self.assertEqual(summary["remediation_status"], info["remediation_status"])
            self.assertEqual(summary["validation_limitations"], info["validation_limitations"])

    def test_remediation_report_contains_verified_status(self):
        info = {
            "remediation_status": "REVIEW REMEDIATION CANDIDATE - NOT APPROVED DATA",
            "validation_limitations": [
                "Experimental derived weak-label validation subset, not an independent validation set.",
            ],
        }
        with tempfile.TemporaryDirectory() as directory, patch(
            "src.evaluation.compare_fewshot_intents.ROOT", Path(directory)
        ), patch(
            "src.evaluation.compare_fewshot_intents.load_few_shot_inputs",
            return_value=((), info, (), "train", {}),
        ), patch(
            "src.evaluation.compare_fewshot_intents._ollama_identity", return_value={}
        ), patch.object(Path, "write_text", side_effect=RuntimeError("report captured")) as write:
            with self.assertRaisesRegex(RuntimeError, "report captured"):
                main(["--use-remediation", "--run-name", "fewshot-remediation"])
            self.assertEqual(json.loads(write.call_args.args[0])["input"], info)

    def test_provenance_requires_original_and_output_training_splits(self):
        examples = demonstrations()[:1]
        item = {
            "id": examples[0].id, "original_split": "train", "output_split": "train",
            "origin": "ai_generated", "human_review_status": "unreviewed",
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data" / "processed" / CANDIDATE_DIRECTORY / "provenance.jsonl"
            path.parent.mkdir(parents=True)

            def write_provenance():
                data = (json.dumps(item) + "\n").encode()
                path.write_bytes(data)
                return hashlib.sha256(data).hexdigest()

            digest = write_provenance()
            self.assertEqual(training_provenance(directory, examples, digest)[item["id"]]["original_split"], "train")
            for key, split in (("original_split", "validation"), ("output_split", "test")):
                item[key] = split
                digest = write_provenance()
                with self.assertRaisesRegex(ValueError, "exclusively from training"):
                    training_provenance(directory, examples, digest)
                item[key] = "train"
            with self.assertRaisesRegex(RuntimeError, "changed"):
                training_provenance(directory, examples, "incorrect hash")

    def test_prompt_uses_training_examples_normalized_input_and_existing_taxonomy(self):
        examples = demonstrations()
        messages = prompt_messages(examples, "  What   is my salary? ")
        self.assertEqual(messages[0], {"role": "system", "content": FEW_SHOT_SYSTEM_PROMPT})
        self.assertEqual(set(OUTPUT_SCHEMA["properties"]["intent"]["enum"]), set(LABELS))
        self.assertEqual(messages[-1], {"role": "user", "content": "What is my salary?"})
        for index, example in enumerate(examples):
            self.assertEqual(messages[1 + 2 * index]["content"], example.normalized_text)
            self.assertEqual(json.loads(messages[2 + 2 * index]["content"]), {"intent": example.intent.value})

    @patch("src.evaluation.compare_fewshot_intents.requests.post")
    def test_mocked_ollama_output_is_strictly_validated(self, post):
        post.return_value = response()
        self.assertEqual(predict_few_shot(" salary ", demonstrations()), "ask_salary")
        request = post.call_args.kwargs
        self.assertEqual(request["json"]["format"], OUTPUT_SCHEMA)
        self.assertEqual(request["json"]["messages"][-1]["content"], "salary")
        self.assertEqual(request["json"]["options"]["temperature"], 0)
        for invalid in (
            response("not json"),
            response("{}"),
            response('{"intent":"not_an_intent"}'),
            response('{"intent":"ask_salary","extra":1}'),
            response('{"intent":"ask_salary","intent":"ask_salary"}'),
            response(done=False),
            response(done_reason="length"),
        ):
            with self.subTest(payload=invalid.json.return_value):
                post.return_value = invalid
                with self.assertRaises(FewShotMalformedResponse):
                    predict_few_shot("salary", demonstrations())
        post.return_value = Mock()
        post.return_value.json.side_effect = ValueError("invalid response JSON")
        with self.assertRaises(FewShotMalformedResponse):
            predict_few_shot("salary", demonstrations())

    @patch("src.evaluation.compare_fewshot_intents.requests.post")
    def test_failure_categories_and_latency_are_scored_separately(self, post):
        examples = demonstrations()
        rows = [record(str(i), "ask_salary", f"input {i}", "validation") for i in range(4)]
        http_error = response()
        http_error.raise_for_status.side_effect = requests.HTTPError("server error")
        post.side_effect = [response(), response("not JSON"), requests.Timeout("timeout"), http_error]
        results = evaluate_records(rows, lambda text: predict_few_shot(text, examples))
        self.assertEqual([row["prediction"] for row in results], ["ask_salary", None, None, None])
        self.assertEqual(results[1]["error"]["type"], FewShotMalformedResponse.__name__)
        self.assertEqual(results[2]["error"]["type"], FewShotAPIError.__name__)
        self.assertEqual(results[3]["error"]["type"], FewShotAPIError.__name__)
        self.assertTrue(all(row["latency_ms"] >= 0 for row in results))
        scores = few_shot_metrics(results)
        self.assertEqual(scores["failure_count"], 3)
        self.assertEqual(scores["malformed_response_count"], 1)
        self.assertEqual(scores["api_failure_count"], 2)
        self.assertEqual(scores["other_failure_count"], 0)
        self.assertAlmostEqual(scores["accuracy"], 1 / 4)

    def test_mocked_runner_writes_only_explicit_few_shot_outputs(self):
        examples = tuple(demonstrations())
        validation = [record("validation-1", "ask_salary", "validation text", "validation")]
        info = {"record_ids": ["validation-1"], "validation_sha256": "validation"}
        provenance = {
            example.id: {
                "original_split": "train", "origin": "ai_generated", "human_review_status": "unreviewed",
            }
            for example in examples
        }
        inputs = (validation, info, examples, "train", provenance)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch("src.evaluation.compare_fewshot_intents.ROOT", root), patch(
                "src.evaluation.compare_fewshot_intents.load_few_shot_inputs", return_value=inputs,
            ), patch("src.evaluation.compare_fewshot_intents._ollama_identity", return_value={"digest": "model"}) as identity, patch(
                "src.evaluation.compare_fewshot_intents.requests.post", return_value=response(),
            ) as post:
                self.assertEqual(main(["--check-inputs"]), 0)
                post.assert_not_called()
                identity.assert_not_called()
                self.assertFalse((root / "reports").exists())
                self.assertEqual(main(["--run-name", "fewshot-test"]), 0)
                self.assertEqual(post.call_count, 2)
                output = root / "reports" / "intent_comparison" / "fewshot-test"
                report = json.loads((output / "report.json").read_text(encoding="utf-8"))
                prediction = json.loads((output / "predictions.jsonl").read_text(encoding="utf-8"))
                self.assertEqual(report["track"], TRACK)
                self.assertEqual(prediction["track"], TRACK)
                self.assertEqual(report["status"], "completed")
                self.assertEqual(report["metrics"]["accuracy"], 1)
                self.assertEqual(report["train_sha256"], "train")
                with self.assertRaises(FileExistsError):
                    main(["--run-name", "fewshot-test"])


if __name__ == "__main__":
    unittest.main()
