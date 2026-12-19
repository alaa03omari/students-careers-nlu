import unittest
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

from src.data.generation import manager


class ExistingPath:
    def exists(self):
        return True


def valid_record(
    intent="ask_salary",
    language="english",
    split="train",
):
    return {
        "intent": intent,
        "language": language,
        "split": split,
    }


class MalformedManagerRecordTests(unittest.TestCase):
    def test_test_status_reads_protected_test_path(self):
        read_paths = []

        def read_jsonl(path, source_name):
            read_paths.append((path, source_name))
            return iter([])

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = root / "manifest.json"
            protected_path = root / "protected.jsonl"
            manifest_path.write_text(
                json.dumps({"status": "PASS"}),
                encoding="utf-8",
            )
            protected_path.write_text("", encoding="utf-8")

            with patch.object(
                manager,
                "TEST_MANIFEST_PATH",
                manifest_path,
            ), patch.object(
                manager,
                "PROTECTED_TEST_PATH",
                protected_path,
            ), patch.object(
                manager,
                "_read_jsonl",
                side_effect=read_jsonl,
            ):
                manager.calculate_test_set_status()

        self.assertEqual(
            read_paths,
            [(protected_path, "protected_test")],
        )

    def test_test_status_refuses_non_pass_manifest(self):
        read_paths = []

        def read_jsonl(path, source_name):
            read_paths.append((path, source_name))
            return iter([])

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = root / "manifest.json"
            protected_path = root / "protected.jsonl"
            manifest_path.write_text(
                json.dumps({"status": "INCOMPLETE"}),
                encoding="utf-8",
            )
            protected_path.write_text("", encoding="utf-8")

            with patch.object(
                manager,
                "TEST_MANIFEST_PATH",
                manifest_path,
            ), patch.object(
                manager,
                "PROTECTED_TEST_PATH",
                protected_path,
            ), patch.object(
                manager,
                "_read_jsonl",
                side_effect=read_jsonl,
            ):
                status = manager.calculate_test_set_status()

        self.assertEqual(status["manifest_status"], "INCOMPLETE")
        self.assertEqual(status["existing"], 0)
        self.assertEqual(read_paths, [])

    def test_test_status_refuses_invalid_manifest(self):
        read_paths = []

        def read_jsonl(path, source_name):
            read_paths.append((path, source_name))
            return iter([])

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = root / "manifest.json"
            protected_path = root / "protected.jsonl"
            manifest_path.write_text("[]", encoding="utf-8")
            protected_path.write_text("", encoding="utf-8")

            with patch.object(
                manager,
                "TEST_MANIFEST_PATH",
                manifest_path,
            ), patch.object(
                manager,
                "PROTECTED_TEST_PATH",
                protected_path,
            ), patch.object(
                manager,
                "_read_jsonl",
                side_effect=read_jsonl,
            ):
                status = manager.calculate_test_set_status()

        self.assertEqual(status["manifest_status"], "INVALID")
        self.assertEqual(status["existing"], 0)
        self.assertEqual(read_paths, [])

    def test_malformed_language_and_split_values_raise_clear_errors(self):
        malformed_values = [[], {}, None, 1]

        for field in ("language", "split"):
            for value in malformed_values:
                with self.subTest(field=field, value=value):
                    record = valid_record()
                    record[field] = value

                    def read_jsonl(path, source_name):
                        if source_name == "approved":
                            return iter([(record, 1)])
                        return iter([])

                    with patch.object(
                        manager,
                        "_read_jsonl",
                        side_effect=read_jsonl,
                    ):
                        with self.assertRaisesRegex(
                            ValueError,
                            f"Unsupported {field}",
                        ):
                            manager.load_existing_counts()

    def test_malformed_intent_values_raise_clear_errors(self):
        malformed_values = [[], {}, None, 1]

        for value in malformed_values:
            with self.subTest(value=value):
                record = valid_record(intent=value)

                def read_jsonl(path, source_name):
                    if source_name == "approved":
                        return iter([(record, 1)])
                    return iter([])

                with patch.object(
                    manager,
                    "_read_jsonl",
                    side_effect=read_jsonl,
                ):
                    with self.assertRaisesRegex(
                        ValueError,
                        "Unsupported intent",
                    ):
                        manager.load_existing_counts()

    def test_test_status_reports_missing_and_malformed_fields(self):
        records = [
            {"split": "test", "language": "english"},
            {"split": "test", "intent": "ask_salary"},
            valid_record(intent=[], split="test"),
            valid_record(intent={}, split="test"),
            valid_record(intent=None, split="test"),
            valid_record(intent=1, split="test"),
            valid_record(language=[], split="test"),
            valid_record(language={}, split="test"),
            valid_record(language=None, split="test"),
            valid_record(language=1, split="test"),
        ]

        for line_number, record in enumerate(records, start=1):
            with self.subTest(record=record):
                with patch.object(
                    manager,
                    "_protected_test_manifest_status",
                    return_value="PASS",
                ), patch.object(
                    manager,
                    "PROTECTED_TEST_PATH",
                    ExistingPath(),
                ), patch.object(
                    manager,
                    "_read_jsonl",
                    return_value=iter([(record, line_number)]),
                ):
                    with self.assertRaisesRegex(
                        ValueError,
                        rf"line {line_number}",
                    ):
                        manager.calculate_test_set_status()

    def test_test_status_reports_unsupported_strings(self):
        records = [
            valid_record(intent="unsupported", split="test"),
            valid_record(language="unsupported", split="test"),
        ]

        for line_number, record in enumerate(records, start=1):
            with self.subTest(record=record):
                with patch.object(
                    manager,
                    "_protected_test_manifest_status",
                    return_value="PASS",
                ), patch.object(
                    manager,
                    "PROTECTED_TEST_PATH",
                    ExistingPath(),
                ), patch.object(
                    manager,
                    "_read_jsonl",
                    return_value=iter([(record, line_number)]),
                ):
                    with self.assertRaisesRegex(
                        ValueError,
                        rf"line {line_number}",
                    ):
                        manager.calculate_test_set_status()

    def test_test_status_reports_invalid_record_in_mixed_input(self):
        records = [
            valid_record(split="test"),
            valid_record(intent="unsupported", split="test"),
            valid_record(split="train"),
        ]

        with patch.object(
            manager,
            "_protected_test_manifest_status",
            return_value="PASS",
        ), patch.object(
            manager,
            "PROTECTED_TEST_PATH",
            ExistingPath(),
        ), patch.object(
            manager,
            "_read_jsonl",
            return_value=iter(
                (record, line_number)
                for line_number, record in enumerate(records, start=1)
            ),
        ):
            with self.assertRaisesRegex(
                ValueError,
                "line 2",
            ):
                manager.calculate_test_set_status()

    def test_test_status_counts_valid_records(self):
        records = [
            valid_record(split="test"),
            valid_record(split="test"),
            valid_record(split="train"),
        ]

        with patch.object(
            manager,
            "_protected_test_manifest_status",
            return_value="PASS",
        ), patch.object(
            manager,
            "PROTECTED_TEST_PATH",
            ExistingPath(),
        ), patch.object(
            manager,
            "_read_jsonl",
            return_value=iter(
                (record, line_number)
                for line_number, record in enumerate(records, start=1)
            ),
        ):
            status = manager.calculate_test_set_status()

        self.assertEqual(status["existing"], 2)
        self.assertEqual(status["target"], 312)
        self.assertEqual(status["missing"], 310)

    def test_valid_records_preserve_existing_counts(self):
        records = [
            valid_record(
                intent="ask_salary",
                language="english",
                split="train",
            ),
            valid_record(
                intent="ask_salary",
                language="english",
                split="validation",
            ),
            valid_record(
                intent="ask_salary",
                language="english",
                split="test",
            ),
        ]

        def read_jsonl(path, source_name):
            if source_name == "approved":
                return iter(
                    (record, line_number)
                    for line_number, record in enumerate(records, start=1)
                )
            return iter([])

        with patch.object(
            manager,
            "_read_jsonl",
            side_effect=read_jsonl,
        ):
            counts = manager.load_existing_counts()

        self.assertEqual(
            counts[
                ("ask_salary", "english", "train")
            ],
            1,
        )
        self.assertEqual(
            counts[
                ("ask_salary", "english", "validation")
            ],
            1,
        )
        self.assertEqual(
            counts[
                ("ask_salary", "english", "test")
            ],
            1,
        )

    def test_missing_major_major_validation_creates_task(self):
        with patch.object(
            manager,
            "load_existing_counts",
            return_value=manager.Counter(),
        ):
            plan = manager.calculate_generation_plan()

        major_major_validation = [
            task
            for task in plan
            if task.get("comparison_type") == "major_major"
            and task["split"] == "validation"
        ]

        self.assertEqual(
            sum(task["missing"] for task in major_major_validation),
            9,
        )

    def test_missing_major_major_train_does_not_create_task(self):
        with patch.object(
            manager,
            "load_existing_counts",
            return_value=manager.Counter(),
        ):
            plan = manager.calculate_generation_plan()

        major_major_train = [
            task
            for task in plan
            if task.get("comparison_type") == "major_major"
            and task["split"] == "train"
        ]

        self.assertEqual(major_major_train, [])

    def test_current_major_major_counts_create_no_missing_tasks(self):
        counts = manager.Counter()
        for language, count in {
            "jordanian_arabic": 24,
            "formal_arabic": 12,
            "code_switching": 12,
            "arabizi": 6,
            "english": 6,
        }.items():
            counts[
                ("compare_paths", language, "train", "major_major")
            ] = count

        for language, count in {
            "jordanian_arabic": 4,
            "formal_arabic": 2,
            "code_switching": 1,
            "arabizi": 1,
            "english": 1,
        }.items():
            counts[
                ("compare_paths", language, "validation", "major_major")
            ] = count

        with patch.object(
            manager,
            "load_existing_counts",
            return_value=counts,
        ):
            plan = manager.calculate_generation_plan()

        major_major_tasks = [
            task
            for task in plan
            if task.get("comparison_type") == "major_major"
        ]

        self.assertEqual(major_major_tasks, [])


if __name__ == "__main__":
    unittest.main()
