import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from src.api.qwen import QwenErrorCategory, QwenInvalidResponse, QwenUnavailable, parse_response
from src.data.normalization import normalize_text
from src.data.validate_dataset import DatasetRecord, SplitType
from src.evaluation import unified
from src.evaluation.compare_fewshot_intents import FewShotAPIError
from src.evaluation.unified_metrics import error_analysis, score_system, slot_pairs, validate_paired_rows


def slot(value, name="major"):
    return {"name": name, "value": value}


def scored_row(record_id, gold_intent, gold_slots, prediction, latency, system="qwen_zero_shot", error=None):
    return {
        "metrics_scope": "experimental_weak_supervision",
        "system": system, "id": record_id, "language": "english",
        "gold": {"intent": gold_intent, "slots": gold_slots},
        "prediction": prediction, "status": "failure" if error else "success",
        "error": {"kind": error, "message": "failed"} if error else None,
        "latency_ms": latency,
    }


def dataset_record(index):
    text = f"salary question {index}"
    return DatasetRecord.model_validate({
        "id": f"validation-{index}", "text": text, "normalized_text": normalize_text(text),
        "intent": "out_of_scope" if index == 0 else "ask_salary",
        "language": "english", "slots": [], "split": "validation",
    })


class UnifiedMetricTests(unittest.TestCase):
    def test_exact_normalized_pairs_preserve_duplicates_and_case(self):
        pairs = slot_pairs([slot(" أَحمد  "), slot("احمد"), slot("A"), slot("a")])
        self.assertEqual(pairs[("major", "احمد")], 2)
        self.assertEqual(pairs[("major", "A")], 1)
        self.assertEqual(pairs[("major", "a")], 1)

    def test_joint_metrics_include_failed_predictions_and_duplicates(self):
        rows = [
            scored_row("1", "ask_salary", [slot("a"), slot("a")],
                       {"intent": "ask_salary", "slots": [slot("a")]}, 5),
            scored_row("2", "out_of_scope", [],
                       {"intent": "out_of_scope", "slots": []}, 10),
            scored_row("3", "ask_salary", [slot("b")], None, 20, error="malformed_output"),
        ]
        result = score_system(rows, True)
        self.assertAlmostEqual(result["accuracy"], 2 / 3)
        self.assertAlmostEqual(result["macro_f1"], 5 / 36)
        self.assertEqual(result["slot_counts"], {
            "true_positives": 1, "false_positives": 0, "false_negatives": 2,
        })
        self.assertEqual(result["slot_f1"], 0.5)
        self.assertAlmostEqual(result["full_message_accuracy"], 1 / 3)
        self.assertEqual(result["out_of_scope_recall"], 1)
        self.assertEqual(result["failure_count"], 1)
        self.assertEqual(result["malformed_output_count"], 1)
        self.assertEqual(result["latency_ms"]["p50"], 10)
        self.assertEqual(result["latency_ms"]["p95"], 20)
        errors = error_analysis(rows, True)
        self.assertEqual(errors[0]["missing_slots"], [{"name": "major", "value": "a", "count": 1}])
        self.assertEqual(errors[1]["reasons"], ["prediction_failed"])
        self.assertEqual(errors[1]["missing_slots"], [{"name": "major", "value": "b", "count": 1}])

    def test_extra_duplicate_and_empty_slot_denominator(self):
        rows = [scored_row("1", "ask_salary", [slot("a")],
                           {"intent": "ask_salary", "slots": [slot("a"), slot("a")]}, 1)]
        result = score_system(rows, True)
        self.assertEqual(result["slot_counts"]["false_positives"], 1)
        self.assertAlmostEqual(result["slot_f1"], 2 / 3)
        self.assertEqual(result["full_message_accuracy"], 0)
        empty = [scored_row("2", "ask_salary", [], {"intent": "ask_salary", "slots": []}, 1)]
        result = score_system(empty, True)
        self.assertIsNone(result["slot_f1"])
        self.assertEqual(result["full_message_accuracy"], 1)
        self.assertIn("slot_f1", result["unsupported_reasons"])
        self.assertIsNone(result["out_of_scope_recall"])

    def test_few_shot_slots_are_unavailable_not_empty(self):
        rows = [scored_row("1", "ask_salary", [slot("a")],
                           {"intent": "ask_salary", "slots": None}, 1, system="qwen_few_shot")]
        result = score_system(rows, False)
        self.assertIsNone(result["slot_f1"])
        self.assertIsNone(result["slot_counts"])
        self.assertIsNone(result["full_message_accuracy"])
        self.assertIn("does not predict slots", result["unsupported_reasons"]["full_message_accuracy"])
        self.assertEqual(error_analysis(rows, False), [])
        self.assertEqual(result["accuracy"], 1)
        rows[0]["prediction"]["slots"] = []
        with self.assertRaisesRegex(ValueError, "slot availability"):
            score_system(rows, False)

    def test_failed_out_of_scope_and_empty_slot_record_is_not_full_match(self):
        rows = [scored_row("1", "out_of_scope", [], None, 1, error="api_failure")]
        result = score_system(rows, True)
        self.assertEqual(result["accuracy"], 0)
        self.assertEqual(result["out_of_scope_recall"], 0)
        self.assertEqual(result["full_message_accuracy"], 0)
        self.assertEqual(result["api_failure_count"], 1)

    def test_same_id_order_and_gold_are_enforced(self):
        records = [dataset_record(0), dataset_record(1)]
        rows = [
            scored_row(record.id, record.intent.value, [], {"intent": "ask_salary", "slots": None}, 1,
                       system="qwen_few_shot")
            for record in records
        ]
        validate_paired_rows(records, {"qwen_few_shot": rows})
        with self.assertRaisesRegex(ValueError, "same validation"):
            validate_paired_rows(records, {"qwen_few_shot": list(reversed(rows))})
        rows[0]["gold"]["slots"] = [slot("unexpected")]
        with self.assertRaisesRegex(ValueError, "gold slots"):
            validate_paired_rows(records, {"qwen_few_shot": rows})


class UnifiedRunnerTests(unittest.TestCase):
    def test_preflight_requires_exactly_251_ordered_validation_records(self):
        records = tuple(dataset_record(index) for index in range(251))
        info = {"record_ids": [record.id for record in records]}
        with patch.object(unified.few_shot, "load_few_shot_inputs") as load:
            load.return_value = (records[:250], info, (), "train", {})
            with self.assertRaisesRegex(ValueError, "251"):
                unified.load_evaluation_inputs()
            load.return_value = (records, {"record_ids": list(reversed(info["record_ids"]))}, (), "train", {})
            with self.assertRaisesRegex(ValueError, "ordered"):
                unified.load_evaluation_inputs()
            invalid = (records[0].model_copy(update={"split": SplitType.TEST}), *records[1:])
            load.return_value = (invalid, info, (), "train", {})
            with self.assertRaisesRegex(ValueError, "Only validation"):
                unified.load_evaluation_inputs()

    def test_remediation_preflight_uses_249_ordered_records(self):
        records = tuple(dataset_record(index) for index in range(249))
        info = {"record_ids": [record.id for record in records]}
        with patch.object(unified.few_shot, "load_few_shot_inputs", return_value=(records, info, (), "train", {})) as load:
            result = unified.load_evaluation_inputs(use_remediation=True)
            self.assertEqual(result[0], records)
            load.assert_called_once_with(use_remediation=True)
            with self.assertRaisesRegex(ValueError, "251"):
                unified.load_evaluation_inputs()

    def test_check_inputs_flag_reports_both_validation_fingerprints(self):
        info = {
            "validation_sha256": "derived", "validation_count": 249,
            "original_validation_sha256": "original", "original_validation_count": 251,
            "remediation_status": "REVIEW REMEDIATION CANDIDATE - NOT APPROVED DATA",
            "validation_limitations": [
                "Experimental derived weak-label validation subset, not an independent validation set.",
            ],
        }
        with patch.object(unified, "load_evaluation_inputs", return_value=((), info, (), "train", {})) as load, patch.object(
            unified, "checkpoint_identity", return_value={}
        ), patch.object(unified, "code_hashes", return_value={}), patch.object(
            unified, "_ollama_identity", side_effect=AssertionError("network")
        ), patch("builtins.print") as output:
            self.assertEqual(unified.main(["--check-inputs", "--use-remediation"]), 0)
            load.assert_called_once_with(use_remediation=True)
            summary = json.loads(output.call_args.args[0])
            self.assertEqual((summary["validation_count"], summary["original_validation_count"]), (249, 251))
            self.assertEqual((summary["validation_sha256"], summary["original_validation_sha256"]), ("derived", "original"))
            self.assertEqual(summary["remediation_status"], info["remediation_status"])
            self.assertEqual(summary["validation_limitations"], info["validation_limitations"])

    def test_remediation_report_contains_verified_status(self):
        info = {
            "checkpoint": "fixture",
            "remediation_status": "REVIEW REMEDIATION CANDIDATE - NOT APPROVED DATA",
            "validation_limitations": [
                "Experimental derived weak-label validation subset, not an independent validation set.",
            ],
        }
        checkpoints = {
            "checkpoints": {
                "intent": {"id2label": {}},
                "slot": {"id2label": {}},
            },
        }
        model = SimpleNamespace(intent_labels={}, slot_labels={}, predict=lambda text: None)
        with tempfile.TemporaryDirectory() as directory, patch.object(unified, "ROOT", Path(directory)), patch.object(
            unified, "load_evaluation_inputs", return_value=((), info, (), "train", {})
        ), patch.object(unified, "checkpoint_identity", return_value=checkpoints), patch.object(
            unified, "code_hashes", return_value={}
        ), patch.object(unified, "_ollama_identity", return_value={}), patch.object(
            unified.AraBertInference, "load", return_value=model
        ), patch.object(Path, "write_text", side_effect=RuntimeError("report captured")) as write:
            with self.assertRaisesRegex(RuntimeError, "report captured"):
                unified.main(["--use-remediation", "--run-name", "remediation"])
            self.assertEqual(json.loads(write.call_args.args[0])["validation"], info)

    def test_normalization_and_failures_are_explicit(self):
        record = DatasetRecord.model_validate({
            "id": "r", "text": "  أَحمد  ", "normalized_text": "احمد",
            "intent": "ask_salary", "language": "formal_arabic", "slots": [], "split": "validation",
        })
        seen = []

        def good(text):
            seen.append(text)
            return {"normalized_text": text, "intent": "ask_salary", "slots": []}

        result = unified.evaluate_record(record, "qwen_zero_shot", good, "cpu")
        self.assertEqual(seen, ["احمد"])
        self.assertEqual(result["status"], "success")
        for system, failure, kind in (
            ("qwen_zero_shot", QwenInvalidResponse("bad"), "malformed_output"),
            ("qwen_few_shot", FewShotAPIError("offline"), "api_failure"),
        ):
            result = unified.evaluate_record(record, system, Mock(side_effect=failure), "cpu")
            self.assertEqual(result["status"], "failure")
            self.assertIsNone(result["prediction"])
            self.assertEqual(result["error"]["kind"], kind)
        bad = lambda text: {"normalized_text": text, "intent": "invalid", "slots": []}
        result = unified.evaluate_record(record, "qwen_zero_shot", bad, "cpu")
        self.assertEqual(result["error"]["kind"], "malformed_output")
        self.assertEqual(result["error"]["category"], "invalid_intent")

    def test_qwen_failure_diagnostics_are_safe_and_preserve_failure_kinds(self):
        record = dataset_record(1)
        private = "private response and message"
        cases = [
            (QwenInvalidResponse(private, category=QwenErrorCategory.INVALID_JSON), "malformed_output", "invalid_json"),
            (QwenUnavailable(private, category=QwenErrorCategory.REQUEST_TIMEOUT), "api_failure", "request_timeout"),
            (RuntimeError(private), "inference_failure", "unknown_error"),
            (Exception(private), "inference_failure", "unknown_error"),
        ]
        for exc, kind, category in cases:
            with self.subTest(category=category):
                result = unified.evaluate_record(record, "qwen_zero_shot", Mock(side_effect=exc), "cpu")
                self.assertEqual(result["error"]["kind"], kind)
                self.assertEqual(result["error"]["category"], category)
                self.assertIsNone(result["prediction"])
                self.assertNotIn(private, json.dumps(result["error"]))
        with self.assertRaises(Exception):
            unified.evaluate_record(record, "arabert", Mock(side_effect=Exception(private)), "cpu")

    def test_diagnostic_error_analysis_omits_slot_values(self):
        secret = "private entity"
        row = scored_row("r", "ask_salary", [slot(secret), slot(secret)], None, 1, error="malformed_output")
        row["error"]["category"] = "invalid_slot_value"
        result = list(unified._safe_error_analysis(row, True))
        self.assertEqual(result[0]["missing_slots"], [{"name": "major", "count": 2}])
        self.assertEqual(result[0]["error"]["category"], "invalid_slot_value")
        self.assertNotIn(secret, json.dumps(result, ensure_ascii=False))

    def test_offset_diagnostic_is_preserved_without_private_text(self):
        record = dataset_record(1)
        private_value = "question"
        raw = {
            "normalized_text": record.normalized_text, "intent": "ask_salary",
            "slots": [{"name": "major", "value": private_value, "start": 0, "end": 5}],
        }
        result = unified.evaluate_record(record, "qwen_zero_shot", lambda text: raw, "cpu")
        self.assertEqual(result["error"]["category"], "invalid_offsets")
        self.assertEqual(result["error"]["offset_diagnostic"], {
            "reason": "substring_mismatch", "slot_type": "major", "start": 0, "end": 5,
            "normalized_text_length": len(record.normalized_text),
        })
        analysis = list(unified._safe_error_analysis(result, True))
        diagnostic = json.dumps([result["error"], analysis], ensure_ascii=False)
        self.assertNotIn(private_value, diagnostic)
        self.assertNotIn(record.text, diagnostic)

        def malformed(text):
            parse_response(json.dumps({
                "intent": raw["intent"], "slots": [{"name": "major", "value": "invented"}],
            }), text)

        parsed_result = unified.evaluate_record(record, "qwen_zero_shot", malformed, "cpu")
        self.assertEqual(parsed_result["error"]["category"], "invalid_slot_value")
        self.assertNotIn("invented", json.dumps(parsed_result["error"]))

    def test_unified_qwen_adapter_accepts_derived_offsets(self):
        record = dataset_record(1)
        reply = Mock()
        reply.json.return_value = {
            "done": True,
            "message": {"content": '{"intent":"ask_salary","slots":[{"name":"job_title","value":"salary"}]}'},
        }
        with patch("src.api.qwen.requests.post", return_value=reply):
            result = unified.evaluate_record(record, "qwen_zero_shot", unified.qwen.predict_qwen, "cpu")
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["prediction"]["slots"], [
            {"name": "job_title", "value": "salary", "start": 0, "end": 6},
        ])

    def test_prompt_metadata_matches_mocked_qwen_requests(self):
        config = unified.prompt_configuration([], {})
        reply = Mock()
        reply.json.return_value = {
            "done": True, "message": {"content": '{"intent":"ask_salary","slots":[]}'},
        }
        with patch("src.api.qwen.requests.post", return_value=reply) as post:
            unified.qwen.predict_qwen("salary")
            request = post.call_args.kwargs
            recorded = config["qwen_zero_shot"]
            self.assertEqual(request["json"]["options"], recorded["options"])
            self.assertEqual(request["json"]["format"], recorded["format"])
            self.assertEqual(request["json"]["messages"][0]["content"], recorded["system_prompt"])
            self.assertEqual(json.loads(request["json"]["messages"][1]["content"]), {"text": "salary"})
            self.assertEqual(recorded["offset_alignment"]["matching"], "exact_unique_including_overlaps")
            self.assertEqual(recorded["offset_alignment"]["duplicate_slots"], "reject")
            self.assertNotIn("word_offsets", recorded)
            self.assertEqual(request["timeout"], recorded["timeout_seconds"])
        reply.json.return_value = {"done": True, "message": {"content": '{"intent":"ask_salary"}'}}
        with patch("src.evaluation.compare_fewshot_intents.requests.post", return_value=reply) as post:
            unified.few_shot.predict_few_shot("salary", [])
            request = post.call_args.kwargs
            recorded = config["qwen_few_shot"]
            self.assertEqual(request["json"]["options"], recorded["options"])
            self.assertEqual(request["json"]["format"], recorded["format"])
            self.assertEqual(request["json"]["messages"][0]["content"], recorded["system_prompt"])
            self.assertEqual(request["timeout"], recorded["timeout_seconds"])

    def test_mocked_251_record_report_preserves_order_and_schema(self):
        records = tuple(dataset_record(index) for index in range(251))
        info = {
            "record_ids": [record.id for record in records], "checkpoint": "intent-checkpoint",
            "validation_sha256": "validation-sha",
        }
        inputs = (records, info, (), "train-sha", {})
        checkpoints = {
            "model_name": "arabert", "model_revision": "revision",
            "checkpoints": {
                "intent": {"id2label": {0: "ask_salary"}},
                "slot": {"id2label": {0: "O"}},
            },
        }
        seen = {name: [] for name in unified.SYSTEMS}

        def joint(system):
            def predict(text):
                seen[system].append(text)
                if system == "qwen_zero_shot" and text.endswith(" 7"):
                    raise QwenInvalidResponse(
                        "private raw model output", category=QwenErrorCategory.INVALID_SLOT_VALUE,
                    )
                return {"normalized_text": text, "intent": "ask_salary", "slots": []}
            return predict

        def few(text, examples):
            seen["qwen_few_shot"].append(text)
            if text.endswith(" 8"):
                raise FewShotAPIError("offline")
            return "ask_salary"

        model = SimpleNamespace(
            intent_labels={0: "ask_salary"}, slot_labels={0: "O"}, predict=joint("arabert"),
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.object(unified, "ROOT", root), patch.object(
                unified, "load_evaluation_inputs", return_value=inputs,
            ), patch.object(unified, "checkpoint_identity", return_value=checkpoints), patch.object(
                unified, "code_hashes", return_value={"source.py": "sha"},
            ), patch.object(unified, "_ollama_identity", return_value={"name": "qwen", "digest": "digest"}) as identity, patch.object(
                unified.AraBertInference, "load", return_value=model,
            ) as load_model, patch.object(
                unified.qwen, "predict_qwen", side_effect=joint("qwen_zero_shot"),
            ), patch.object(unified.few_shot, "predict_few_shot", side_effect=few):
                self.assertEqual(unified.main(["--check-inputs"]), 0)
                identity.assert_not_called()
                load_model.assert_not_called()
                self.assertFalse((root / "reports").exists())
                self.assertEqual(unified.main(["--run-name", "unified-test"]), 0)
                expected = [record.normalized_text for record in records]
                for values in seen.values():
                    self.assertEqual(values, [expected[0], *expected])
                output = root / "reports" / "unified_evaluation" / "unified-test"
                report = json.loads((output / "report.json").read_text(encoding="utf-8"))
                rows = [json.loads(line) for line in (output / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]
                errors = [json.loads(line) for line in (output / "error_analysis.jsonl").read_text(encoding="utf-8").splitlines()]
                self.assertEqual(report["status"], "completed")
                self.assertEqual(report["metrics_scope"], "experimental_weak_supervision")
                self.assertEqual(report["validation"]["validation_sha256"], "validation-sha")
                self.assertEqual(report["ollama"]["digest"], "digest")
                self.assertEqual(report["record_count"], 251)
                self.assertEqual(len(rows), 753)
                self.assertTrue(all(row["metrics_scope"] == "experimental_weak_supervision" for row in rows))
                for system in unified.SYSTEMS:
                    self.assertEqual([row["id"] for row in rows if row["system"] == system], info["record_ids"])
                self.assertEqual(report["systems"]["qwen_zero_shot"]["malformed_output_count"], 1)
                self.assertEqual(report["systems"]["qwen_few_shot"]["api_failure_count"], 1)
                self.assertIsNone(report["systems"]["qwen_few_shot"]["slot_f1"])
                self.assertIsNone(report["systems"]["qwen_few_shot"]["full_message_accuracy"])
                self.assertEqual(report["systems"]["qwen_few_shot"]["latency_scope"], "intent_only")
                self.assertEqual(report["systems"]["arabert"]["latency_scope"], "intent_and_slots")
                for warmup in report["warmups"].values():
                    self.assertNotIn("gold", warmup)
                    self.assertNotIn("prediction", warmup)
                self.assertTrue(any(error["reasons"] == ["prediction_failed"] for error in errors))
                failed = next(row for row in rows if row["system"] == "qwen_zero_shot" and row["status"] == "failure")
                self.assertEqual(failed["error"]["category"], "invalid_slot_value")
                analysis = next(error for error in errors if error["id"] == failed["id"] and error["system"] == failed["system"])
                self.assertEqual(analysis["error"]["category"], "invalid_slot_value")
                self.assertNotIn("private raw model output", json.dumps([rows, errors]))
                with self.assertRaises(FileExistsError):
                    unified.main(["--run-name", "unified-test"])


if __name__ == "__main__":
    unittest.main()
