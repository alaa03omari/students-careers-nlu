import hashlib
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from src.data.validate_dataset import DatasetRecord
from src.evaluation.arabert_metrics import intent_metrics, slot_metrics
from src.models.arabert_data import (
    INTENT_LABELS,
    SLOT_TO_ID,
    encode_record,
    load_approved,
    readiness,
)
from src.models.arabert_weak_data import CANDIDATE_DIRECTORY, load_weak_candidate
from src.models.train_arabert import _encoded_weak_records, main


def record(record_id="one", split="train", intent="ask_salary", text="software engineering"):
    return {
        "id": record_id,
        "text": text,
        "normalized_text": text,
        "language": "english",
        "intent": intent,
        "slots": [],
        "split": split,
    }


class FakeTokenizer:
    is_fast = True
    model_input_names = ["input_ids", "attention_mask"]

    def __init__(self, offsets):
        self.offsets = offsets

    def __call__(self, text, **kwargs):
        return {
            "input_ids": list(range(len(self.offsets))),
            "attention_mask": [1] * len(self.offsets),
            "offset_mapping": self.offsets,
        }


class AraBertDataTests(unittest.TestCase):
    def test_subwords_and_multiple_tokens_receive_bio_labels(self):
        item = record()
        item["slots"] = [{
            "name": "major", "value": "software engineering", "start": 0, "end": 20,
        }]
        token = FakeTokenizer([(0, 0), (0, 4), (4, 8), (9, 15), (15, 20), (0, 0)])
        _, labels = encode_record(DatasetRecord.model_validate(item), token, 8)
        self.assertEqual(labels, [
            -100, SLOT_TO_ID["B-major"], SLOT_TO_ID["I-major"],
            SLOT_TO_ID["I-major"], SLOT_TO_ID["I-major"], -100,
        ])

    def test_alignment_rejects_truncation_crossing_and_overlap(self):
        item = record(text="software engineering")
        item["slots"] = [{"name": "major", "value": "software", "start": 0, "end": 8}]
        validated = DatasetRecord.model_validate(item)
        with self.assertRaisesRegex(ValueError, "exceeds max_length"):
            encode_record(validated, FakeTokenizer([(0, 0), (0, 8), (9, 20), (0, 0)]), 3)
        with self.assertRaisesRegex(ValueError, "crossing a slot boundary"):
            encode_record(validated, FakeTokenizer([(0, 0), (0, 10), (10, 20), (0, 0)]), 8)
        item["slots"].append({"name": "job_title", "value": "soft", "start": 0, "end": 4})
        with self.assertRaisesRegex(ValueError, "overlapping slots"):
            encode_record(DatasetRecord.model_validate(item), FakeTokenizer([(0, 8)]), 8)

    def test_alignment_rejects_uncovered_non_whitespace(self):
        item = record(text="software")
        item["slots"] = [{"name": "major", "value": "software", "start": 0, "end": 8}]
        with self.assertRaisesRegex(ValueError, "unaligned slot character"):
            encode_record(DatasetRecord.model_validate(item), FakeTokenizer([(0, 2), (3, 8)]), 8)

    def test_loads_only_canonical_approved_file_and_rejects_test_split(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "data" / "raw" / "dataset.jsonl"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(record()) + "\n", encoding="utf-8")
            original = Path.read_bytes

            def guarded_read(target):
                if "drafts" in target.parts or "test" in target.parts:
                    self.fail("Forbidden dataset path read")
                return original(target)

            with patch.object(Path, "read_bytes", guarded_read):
                items, _ = load_approved(root)
            self.assertEqual(len(items), 1)
            path.write_text(json.dumps(record(split="test")) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "not train/validation"):
                load_approved(root)

    def test_symlink_alias_and_duplicate_records_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            path = root / "data" / "raw" / "dataset.jsonl"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(record()) + "\n" + json.dumps(record("two")) + "\n",
                            encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate approved message"):
                load_approved(root)
            resolve = Path.resolve

            def resolved(target, *args, **kwargs):
                if target == path:
                    return root / "data" / "drafts" / "generated_drafts.jsonl"
                return resolve(target, *args, **kwargs)

            with patch.object(Path, "resolve", resolved), patch.object(Path, "read_bytes") as read:
                with self.assertRaisesRegex(ValueError, "symlink"):
                    load_approved(root)
                read.assert_not_called()

    def test_gate_requires_exact_minimums_and_all_intents(self):
        train = [
            DatasetRecord.model_validate(record(str(index), intent=INTENT_LABELS[index % 12],
                                                 text=f"train {index}"))
            for index in range(1404)
        ]
        validation = [
            DatasetRecord.model_validate(record(f"v{index}", split="validation",
                                                 intent=INTENT_LABELS[index % 12],
                                                 text=f"validation {index}"))
            for index in range(300)
        ]
        self.assertTrue(readiness(train + validation)["ready"])
        self.assertFalse(readiness(train[:-1] + validation)["ready"])
        self.assertFalse(readiness(train + validation[:-1])["ready"])
        missing = [row for row in validation if row.intent.value != INTENT_LABELS[-1]]
        missing.extend(missing[:300 - len(missing)])
        self.assertFalse(readiness(train + missing)["ready"])

    def test_training_is_blocked_before_importing_or_loading_models(self):
        approved = [DatasetRecord.model_validate(record())]
        with patch("src.models.train_arabert.load_approved", return_value=(approved, "hash")):
            with self.assertRaisesRegex(RuntimeError, "Training blocked"):
                main(["--run-name", "must-not-start"])


class AraBertMetricTests(unittest.TestCase):
    def test_intent_accuracy_and_macro_f1_use_all_intents(self):
        result = intent_metrics([0, 1, 1, 0], [0, 0, 1, 1])
        self.assertEqual(result["accuracy"], 0.5)
        self.assertAlmostEqual(result["macro_f1"], 1 / 12)

    def test_entity_metrics_require_exact_span_and_ignore_special_tokens(self):
        o, bm, im, bc = (SLOT_TO_ID[key] for key in ("O", "B-major", "I-major", "B-city"))
        gold = [[-100, bm, im, o, bc, -100]]
        predicted = [[o, bm, im, o, bm, o]]
        metrics = slot_metrics(predicted, gold)
        self.assertEqual((metrics["precision"], metrics["recall"], metrics["f1"]), (0.5, 0.5, 0.5))
        self.assertEqual((metrics["true_positives"], metrics["false_positives"], metrics["false_negatives"]),
                         (1, 1, 1))


class WeakLabelDataTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.directory = self.root / "data" / "processed" / CANDIDATE_DIRECTORY
        self.directory.mkdir(parents=True)
        self.provenance = []
        distributions = {}
        for split in ("train", "validation"):
            rows, statuses = [], []
            for index, intent in enumerate(INTENT_LABELS):
                source_hash = hashlib.sha256(f"{split}-{index}".encode()).hexdigest()
                if index == 0:
                    origin, status, record_id = "ai_generated", "unreviewed", "DRAFT-" + source_hash
                elif index == 1:
                    origin, status, record_id = "ai_generated", "approved_recorded", "HUM-" + source_hash
                else:
                    origin, status, record_id = "legacy_approved_origin_unknown", "approved_legacy", source_hash
                rows.append(record(record_id, split, intent, f"{split} example {index}"))
                item = {
                    "id": record_id, "output_split": split, "original_split": split,
                    "origin": origin, "human_review_status": status, "source_line": index + 1,
                    "source": "data/drafts/generated_drafts.jsonl" if origin == "ai_generated"
                              else "data/raw/dataset.jsonl",
                }
                if origin == "ai_generated":
                    item.update({
                        "source_line_sha256": source_hash,
                        "corrections_applied": False,
                        "reviewer_identity_placeholder": status == "approved_recorded",
                        "review_decision_id": 1 if status == "approved_recorded" else None,
                    })
                self.provenance.append(item)
                statuses.append(status)
            (self.directory / f"{split}.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
            )
            distributions[split] = {"count": len(rows), "human_review_status": dict(Counter(statuses))}
        self.provenance.append({"id": "test-not-loaded", "output_split": "test"})
        self.manifest = {
            "status": "PROVISIONAL_WEAK_LABELS_NOT_APPROVED_FOR_TRAINING",
            "distributions": distributions,
            "output_sha256": {},
        }
        self.write_provenance()

    def write_provenance(self):
        (self.directory / "provenance.jsonl").write_text(
            "".join(json.dumps(item) + "\n" for item in self.provenance), encoding="utf-8"
        )
        for name in ("train.jsonl", "validation.jsonl", "provenance.jsonl"):
            self.manifest["output_sha256"][name] = hashlib.sha256(
                (self.directory / name).read_bytes()
            ).hexdigest()
        (self.directory / "manifest.json").write_text(json.dumps(self.manifest), encoding="utf-8")

    def test_explicit_loader_reports_overlapping_provenance_and_never_opens_test(self):
        original_open = Path.open

        def guarded_open(path, *args, **kwargs):
            if path.name == "test.jsonl":
                self.fail("Experimental training must never read the test dataset")
            return original_open(path, *args, **kwargs)

        with patch.object(Path, "open", guarded_open):
            records, info = load_weak_candidate(self.root)
        self.assertEqual(len(records), 24)
        self.assertEqual(info["counts"]["train"], {
            "count": 12, "human_approved_recorded_or_legacy": 11, "unreviewed": 1,
            "ai_generated": 2, "legacy_origin_unknown": 10, "placeholder_reviewer_identity": 1,
        })
        with patch("src.models.train_arabert.load_weak_candidate",
                   side_effect=lambda: load_weak_candidate(self.root)), patch(
            "src.models.train_arabert.load_approved", side_effect=AssertionError("canonical loader used")
        ), patch.object(Path, "open", guarded_open):
            self.assertEqual(main(["--experimental-weak-labels", "--check-data"]), 0)

    def test_hash_tampering_is_rejected(self):
        with (self.directory / "train.jsonl").open("a", encoding="utf-8") as file:
            file.write("{}\n")
        with self.assertRaisesRegex(ValueError, "hash mismatch: train"):
            load_weak_candidate(self.root)

    def test_missing_duplicate_and_inconsistent_provenance_are_rejected(self):
        original = list(self.provenance)
        for mutation, error in (
            (lambda items: items.pop(0), "provenance IDs differ"),
            (lambda items: items.append(items[0].copy()), "duplicate provenance ID"),
            (lambda items: items[0].update(output_split="validation"), "Provenance split mismatch"),
            (lambda items: items[0].update(human_review_status="approved_legacy"), "origin/status"),
        ):
            with self.subTest(error=error):
                self.provenance = [item.copy() for item in original]
                mutation(self.provenance)
                self.write_provenance()
                with self.assertRaisesRegex(ValueError, error):
                    load_weak_candidate(self.root)

    def test_slot_boundary_exclusions_are_explicit_and_never_remove_intent_records(self):
        crossing = record("crossing")
        crossing["slots"] = [{"name": "major", "value": "software", "start": 0, "end": 8}]
        records = [
            DatasetRecord.model_validate(crossing),
            DatasetRecord.model_validate(record("valid")),
            DatasetRecord.model_validate(record("validation", split="validation")),
        ]
        tokenizer = FakeTokenizer([(0, 0), (0, 10), (10, 20), (0, 0)])
        with self.assertRaisesRegex(ValueError, "--exclude-unalignable-slots"):
            _encoded_weak_records(records, tokenizer, 8, False)
        encoded, exclusions = _encoded_weak_records(records, tokenizer, 8, True)
        self.assertEqual((len(encoded["intent"][0]), len(encoded["slot"][0])), (2, 1))
        self.assertEqual(exclusions["train"][0]["id"], "crossing")
        self.assertEqual(exclusions["validation"], [])
        with self.assertRaisesRegex(ValueError, "exceeds max_length"):
            _encoded_weak_records(records, tokenizer, 3, True)
        forbidden = DatasetRecord.model_validate(record("forbidden", split="test"))
        with self.assertRaisesRegex(ValueError, "forbidden split"):
            _encoded_weak_records(records + [forbidden], tokenizer, 8, True)


if __name__ == "__main__":
    unittest.main()
