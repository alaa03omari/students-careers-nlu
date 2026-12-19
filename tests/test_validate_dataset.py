import json
import tempfile
import unittest
from pathlib import Path

from src.data.validate_dataset import (
    check_duplicate_ids,
    check_duplicate_messages,
    check_split_leakage,
    load_dataset,
    validate_records,
)


def valid_record(
    record_id="record-1",
    text="hello",
    split="train",
):
    return {
        "id": record_id,
        "text": text,
        "normalized_text": text,
        "language": "english",
        "intent": "ask_salary",
        "slots": [],
        "split": split,
    }


class RobustDatasetValidationTests(unittest.TestCase):
    def test_non_dictionary_record_is_reported_as_invalid(self):
        valid, errors = validate_records([[], 1, "bad", None])

        self.assertEqual(valid, [])
        self.assertEqual(len(errors), 4)
        self.assertTrue(
            all(error["record_id"] == "UNKNOWN" for error in errors)
        )

    def test_invalid_field_types_are_reported_as_invalid(self):
        record = valid_record()
        record["normalized_text"] = []
        record["split"] = []

        valid, errors = validate_records([record])

        self.assertEqual(valid, [])
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0]["record_id"], "record-1")

    def test_duplicate_ids_skip_non_dictionary_records(self):
        records = [
            valid_record("duplicate"),
            [],
            valid_record("duplicate"),
            1,
        ]

        self.assertEqual(check_duplicate_ids(records), ["duplicate"])

    def test_duplicate_messages_skip_non_dictionary_records(self):
        records = [
            valid_record("record-1"),
            [],
            valid_record("record-2"),
            "bad",
        ]

        self.assertEqual(
            check_duplicate_messages(records),
            ["record-2"],
        )

    def test_split_leakage_skips_non_dictionary_records(self):
        records = [
            valid_record("train", split="train"),
            [],
            valid_record("validation", split="validation"),
            None,
        ]

        self.assertEqual(
            check_split_leakage(records),
            [
                {
                    "id": "validation",
                    "split": "validation",
                    "duplicate_in": "train",
                }
            ],
        )

    def test_mixed_file_preserves_valid_counts_and_checks(self):
        records = [
            valid_record("record-1"),
            [],
            1,
            "bad",
            None,
            valid_record("record-2", split="validation"),
        ]

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dataset.jsonl"
            path.write_text(
                "\n".join(json.dumps(record) for record in records) + "\n",
                encoding="utf-8",
            )

            loaded = load_dataset(path)
            valid, errors = validate_records(loaded)

            self.assertEqual(len(valid), 2)
            self.assertEqual(len(errors), 4)
            self.assertEqual(check_duplicate_ids(loaded), [])
            self.assertEqual(
                check_duplicate_messages(loaded),
                ["record-2"],
            )
            self.assertEqual(
                check_split_leakage(loaded),
                [
                    {
                        "id": "record-2",
                        "split": "validation",
                        "duplicate_in": "train",
                    }
                ],
            )

    def test_mixed_collection_preserves_counts_and_safe_checks(self):
        valid_record_item = valid_record("record-1")
        invalid_record_item = valid_record("record-2")
        invalid_record_item["normalized_text"] = []
        invalid_record_item["split"] = []

        records = [
            valid_record_item,
            [],
            invalid_record_item,
        ]

        valid, errors = validate_records(records)

        self.assertEqual(len(valid), 1)
        self.assertEqual(len(errors), 2)
        self.assertEqual(check_duplicate_ids(records), [])
        self.assertEqual(check_duplicate_messages(records), [])
        self.assertEqual(check_split_leakage(records), [])


if __name__ == "__main__":
    unittest.main()
