import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src.data.validate_dataset import DatasetRecord
from src.evaluation.compare_intents import (
    DESCRIPTIONS,
    LABELS,
    MODEL_FILES,
    OUTPUT_SCHEMA,
    RUN_NAME,
    REMEDIATION_PAIRS,
    SYSTEM_PROMPT,
    _remediation_validation,
    checkpoint_labels,
    evaluate_records,
    load_inputs,
    main,
    metrics,
    paired_results,
    parse_qwen,
)
from src.models.arabert_weak_data import CANDIDATE_DIRECTORY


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


class RemediationValidationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.candidate = self.root / "data" / "processed" / CANDIDATE_DIRECTORY
        self.remediation = self.root / "data" / "processed" / "weak-label-remediation"
        self.candidate.mkdir(parents=True)
        self.remediation.mkdir(parents=True)
        self.excluded = list(REMEDIATION_PAIRS)

        def make_record(index, split, record_id):
            text = f"{split} message {index}"
            return DatasetRecord.model_validate({
                "id": record_id, "text": text, "normalized_text": text,
                "language": "english", "intent": LABELS[index % len(LABELS)],
                "slots": [], "split": split,
            })

        train_ids = list(REMEDIATION_PAIRS.values()) + [
            f"train-{index}" for index in range(1270)
        ]
        validation_ids = self.excluded + [f"validation-{index}" for index in range(249)]
        train = [make_record(index, "train", record_id) for index, record_id in enumerate(train_ids)]
        validation = [
            make_record(index, "validation", record_id)
            for index, record_id in enumerate(validation_ids)
        ]
        self.records = train + validation

        def lines(records):
            return [
                (json.dumps(record.model_dump(mode="json")) + "\n").encode()
                for record in records
            ]

        self.train_bytes = b"".join(lines(train))
        self.original_lines = lines(validation)
        self.original_bytes = b"".join(self.original_lines)
        self.derived_bytes = b"".join(self.original_lines[2:])
        self.quarantine_bytes = b"".join(self.original_lines[:2])
        (self.candidate / "train.jsonl").write_bytes(self.train_bytes)
        (self.candidate / "validation.jsonl").write_bytes(self.original_bytes)
        (self.remediation / "validation.jsonl").write_bytes(self.derived_bytes)
        (self.remediation / "quarantine.jsonl").write_bytes(self.quarantine_bytes)
        digest = lambda data: hashlib.sha256(data).hexdigest()
        self.data_info = {
            "input_sha256": {
                "train.jsonl": digest(self.train_bytes),
                "validation.jsonl": digest(self.original_bytes),
                "provenance.jsonl": "provenance-hash",
            },
            "manifest_sha256": "manifest-hash",
            "counts": {"validation": {"count": 251}},
        }
        source = Path("data") / "processed" / CANDIDATE_DIRECTORY
        self.metadata = {
            "status": "REVIEW REMEDIATION CANDIDATE - NOT APPROVED DATA",
            "source_files": {
                "train": {"path": str(source / "train.jsonl"), "sha256": digest(self.train_bytes), "records": 1272},
                "validation": {"path": str(source / "validation.jsonl"), "sha256": digest(self.original_bytes), "records": 251},
            },
            "counts": {
                "train_before": 1272, "train_after": 1272, "validation_before": 251,
                "validation_after": 249, "quarantined": 2,
            },
            "outputs": {
                "validation.jsonl": {"sha256": digest(self.derived_bytes), "records": 249},
                "quarantine.jsonl": {"sha256": digest(self.quarantine_bytes), "records": 2},
            },
            "quarantine": [
                {
                    "quarantined_id": record_id,
                    "source_path": str(source / "validation.jsonl"),
                    "source_line": index + 1,
                    "source_line_sha256_including_line_ending": digest(self.original_lines[index]),
                    "retained_train_id": REMEDIATION_PAIRS[record_id],
                }
                for index, record_id in enumerate(self.excluded)
            ],
        }
        self.write_metadata()

    def write_metadata(self):
        (self.remediation / "remediation.json").write_text(json.dumps(self.metadata), encoding="utf-8")

    def rewrite_output(self, name, data):
        (self.remediation / name).write_bytes(data)
        self.metadata["outputs"][name]["sha256"] = hashlib.sha256(data).hexdigest()
        self.write_metadata()

    def test_valid_subset_and_original_checkpoint_provenance(self):
        checkpoint = self.root / "models" / "arabert" / "experimental_weak" / RUN_NAME / "intent" / "epoch-003"
        checkpoint.mkdir(parents=True)
        for name in MODEL_FILES:
            (checkpoint / name).write_text(
                json.dumps(config_for(LABELS)) if name == "config.json" else "fixture", encoding="utf-8"
            )
        training_metadata = {
            "status": "completed", "metrics_scope": "experimental_weak_supervision",
            "dataset_sha256": {
                "train.jsonl": self.data_info["input_sha256"]["train.jsonl"],
                "validation.jsonl": self.data_info["input_sha256"]["validation.jsonl"],
            },
            "data_gate": {"manifest_sha256": "manifest-hash"},
            "task_counts": {"intent": {"validation": 251}},
            "tasks": {"intent": {"checkpoint": str(checkpoint)}},
            "config": {"max_length": 128},
        }
        meta = self.root / "reports" / "arabert" / "experimental_weak" / RUN_NAME / "metadata.json"
        meta.parent.mkdir(parents=True)
        meta.write_text(json.dumps(training_metadata), encoding="utf-8")
        with patch("src.evaluation.compare_intents.load_weak_candidate", return_value=(self.records, self.data_info)):
            original, old_info = load_inputs(self.root)
            selected, info = load_inputs(self.root, use_remediation=True)
            self.assertEqual(len(original), 251)
            self.assertNotIn("validation_selection", old_info)
            self.assertEqual([record.id for record in selected], [record.id for record in original[2:]])
            self.assertEqual(info["validation_count"], 249)
            self.assertEqual(info["original_validation_count"], 251)
            self.assertEqual(info["original_validation_sha256"], self.data_info["input_sha256"]["validation.jsonl"])
            self.assertEqual(info["validation_sha256"], self.metadata["outputs"]["validation.jsonl"]["sha256"])
            self.assertEqual(info["remediation_status"], self.metadata["status"])
            self.assertIn("Experimental derived", info["validation_limitations"][0])
            self.assertIn("not an independent validation set", info["validation_limitations"][0])
            from src.evaluation import compare_fewshot_intents, unified

            with patch.object(compare_fewshot_intents, "load_weak_candidate",
                              return_value=(self.records, self.data_info)), patch.object(
                compare_fewshot_intents, "select_examples", return_value=()
            ), patch.object(compare_fewshot_intents, "training_provenance", return_value={}):
                few_shot = compare_fewshot_intents.load_few_shot_inputs(self.root, use_remediation=True)
                self.assertEqual(few_shot[0], selected)
                self.assertEqual(few_shot[1], info)
                load_few_shot = compare_fewshot_intents.load_few_shot_inputs
                with patch.object(
                    compare_fewshot_intents, "load_few_shot_inputs",
                    side_effect=lambda *, use_remediation: load_few_shot(
                        self.root, use_remediation=use_remediation
                    ),
                ):
                    unified_inputs = unified.load_evaluation_inputs(use_remediation=True)
                    self.assertEqual(unified_inputs[0], selected)
                    self.assertEqual(unified_inputs[1], info)
            training_metadata["dataset_sha256"]["train.jsonl"] = "wrong"
            meta.write_text(json.dumps(training_metadata), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Training hash differs"):
                load_inputs(self.root, use_remediation=True)

    def test_wrong_hash_and_status_fail_closed(self):
        self.metadata["outputs"]["validation.jsonl"]["sha256"] = "wrong"
        self.write_metadata()
        with self.assertRaisesRegex(ValueError, "hash or count"):
            _remediation_validation(self.root, self.records, self.data_info)
        self.metadata["outputs"]["validation.jsonl"]["sha256"] = hashlib.sha256(self.derived_bytes).hexdigest()
        self.metadata["status"] = "APPROVED"
        self.write_metadata()
        with self.assertRaisesRegex(ValueError, "not approved"):
            _remediation_validation(self.root, self.records, self.data_info)

    def test_modified_record_duplicate_id_and_wrong_split_fail_closed(self):
        original = [json.loads(line) for line in self.derived_bytes.splitlines()]
        for kind in ("modified", "duplicate", "split", "order"):
            rows = [dict(row) for row in original]
            if kind == "modified":
                rows[0]["text"] = "changed"
            elif kind == "duplicate":
                rows[0]["id"] = rows[1]["id"]
            elif kind == "split":
                rows[0]["split"] = "train"
            else:
                rows[0], rows[1] = rows[1], rows[0]
            data = b"".join((json.dumps(row) + "\n").encode() for row in rows)
            self.rewrite_output("validation.jsonl", data)
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, "ordered subset"):
                _remediation_validation(self.root, self.records, self.data_info)

    def test_extra_exclusion_and_altered_quarantine_fail_closed(self):
        self.metadata["quarantine"].append(dict(self.metadata["quarantine"][0]))
        self.write_metadata()
        with self.assertRaisesRegex(ValueError, "declare two"):
            _remediation_validation(self.root, self.records, self.data_info)
        self.metadata["quarantine"].pop()
        self.rewrite_output("quarantine.jsonl", self.quarantine_bytes.replace(b"message", b"changed", 1))
        with self.assertRaisesRegex(ValueError, "ordered subset"):
            _remediation_validation(self.root, self.records, self.data_info)

    def test_altered_quarantine_source_provenance_fails_closed(self):
        item = self.metadata["quarantine"][0]
        for key, value in (
            ("source_line", 2),
            ("source_path", "different-validation.jsonl"),
            ("source_line_sha256_including_line_ending", "wrong"),
        ):
            original = item[key]
            item[key] = value
            self.write_metadata()
            with self.subTest(field=key), self.assertRaisesRegex(ValueError, "quarantine provenance"):
                _remediation_validation(self.root, self.records, self.data_info)
            item[key] = original

    def test_altered_retained_id_fails_closed(self):
        self.metadata["quarantine"][0]["retained_train_id"] = self.records[1].id
        self.write_metadata()
        with self.assertRaisesRegex(ValueError, "quarantine provenance"):
            _remediation_validation(self.root, self.records, self.data_info)

    def test_missing_retained_record_fails_even_with_matching_source_hashes(self):
        records = list(self.records)
        records[0] = records[0].model_copy(update={"id": "replacement-train-id"})
        train_bytes = b"".join(
            (json.dumps(record.model_dump(mode="json")) + "\n").encode()
            for record in records[:1272]
        )
        (self.candidate / "train.jsonl").write_bytes(train_bytes)
        digest = hashlib.sha256(train_bytes).hexdigest()
        self.data_info["input_sha256"]["train.jsonl"] = digest
        self.metadata["source_files"]["train"]["sha256"] = digest
        self.write_metadata()
        with self.assertRaisesRegex(ValueError, "quarantine provenance"):
            _remediation_validation(self.root, records, self.data_info)

    def test_altered_retained_record_fails_original_hash_check(self):
        changed = self.train_bytes.replace(b"train message 0", b"changed message", 1)
        self.assertNotEqual(changed, self.train_bytes)
        (self.candidate / "train.jsonl").write_bytes(changed)
        with self.assertRaisesRegex(ValueError, "Original candidate inputs changed"):
            _remediation_validation(self.root, self.records, self.data_info)

    def test_check_inputs_flag_selects_remediation_without_inference(self):
        info = {
            "validation_sha256": "derived", "validation_count": 249,
            "original_validation_sha256": "original", "original_validation_count": 251,
            "remediation_status": "REVIEW REMEDIATION CANDIDATE - NOT APPROVED DATA",
            "validation_limitations": [
                "Experimental derived weak-label validation subset, not an independent validation set.",
            ],
        }
        with patch("src.evaluation.compare_intents.load_inputs", return_value=((), info)) as load, patch(
            "src.evaluation.compare_intents._ollama_identity", side_effect=AssertionError("network")
        ), patch("builtins.print") as output:
            self.assertEqual(main(["--check-inputs", "--use-remediation"]), 0)
            load.assert_called_once_with(use_remediation=True)
            self.assertEqual(json.loads(output.call_args.args[0]), info)

    def test_remediation_report_contains_verified_status(self):
        info = {
            "remediation_status": "REVIEW REMEDIATION CANDIDATE - NOT APPROVED DATA",
            "validation_limitations": [
                "Experimental derived weak-label validation subset, not an independent validation set.",
            ],
        }
        with tempfile.TemporaryDirectory() as directory, patch(
            "src.evaluation.compare_intents.ROOT", Path(directory)
        ), patch("src.evaluation.compare_intents.load_inputs", return_value=((), info)), patch(
            "src.evaluation.compare_intents._ollama_identity", return_value={}
        ), patch.object(Path, "write_text", side_effect=RuntimeError("report captured")) as write:
            with self.assertRaisesRegex(RuntimeError, "report captured"):
                main(["--use-remediation", "--run-name", "remediation", "--device", "cpu"])
            self.assertEqual(json.loads(write.call_args.args[0])["input"], info)


if __name__ == "__main__":
    unittest.main()
