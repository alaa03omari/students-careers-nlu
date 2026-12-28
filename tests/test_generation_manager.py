import unittest
import json
import io
import os
import tempfile
import builtins
from pathlib import Path
from unittest.mock import Mock, patch

from src.data.generation import config, generator, manager, ordinary_sources, quality, runner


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
    def setUp(self):
        source_patch = patch.object(
            manager,
            "ordinary_source_paths",
            return_value=((Path("approved"), "approved"), (Path("drafts"), "draft")),
        )
        source_patch.start()
        self.addCleanup(source_patch.stop)

    def test_plan_output_never_requests_evaluation_status(self):
        with (
            patch.object(manager, "_read_jsonl", return_value=iter(())),
            patch.object(manager, "calculate_test_set_status", side_effect=AssertionError),
            patch.object(manager, "_protected_test_manifest_status", side_effect=AssertionError),
            patch("builtins.print") as output,
        ):
            manager.print_generation_plan()
        self.assertNotIn("Protected Test", str(output.call_args_list))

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
        self.assertNotIn(("ask_salary", "english", "test"), counts)

    def test_planning_rejects_misclassified_non_test_source(self):
        with patch.object(
            manager, "_read_jsonl", return_value=iter([(valid_record(split="test"), 1)])
        ):
            with self.assertRaisesRegex(ValueError, "Unsupported split"):
                manager.load_existing_counts()

    def test_generation_runner_plans_without_protected_reporting(self):
        def safe_plan():
            manager.calculate_generation_plan()
            return []

        with (
            patch.object(manager, "_read_jsonl", return_value=iter(())),
            patch.object(manager, "calculate_test_set_status", side_effect=AssertionError),
            patch.object(manager, "_protected_test_manifest_status", side_effect=AssertionError),
            patch.object(runner, "calculate_generation_plan", side_effect=safe_plan) as plan,
            patch.object(runner, "check_ollama_connection", return_value=True),
            patch.object(runner, "generate_examples", side_effect=AssertionError),
            patch("builtins.print"),
        ):
            runner.run_generation(selected_intents=["ask_salary"], selected_splits=["train"])
            plan.assert_called_once()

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


class GenerationSourceConfigurationTests(unittest.TestCase):
    def test_planner_duplicate_checker_and_writer_share_nonlegacy_paths(self):
        self.assertEqual(
            ordinary_sources.GENERATION_APPROVED_PATH, config.GENERATION_APPROVED_PATH
        )
        self.assertEqual(
            ordinary_sources.GENERATION_DRAFTS_PATH, generator.GENERATION_DRAFTS_PATH
        )
        self.assertEqual(generator.GENERATION_DRAFTS_PATH, config.GENERATION_DRAFTS_PATH)
        for ordinary in (config.GENERATION_APPROVED_PATH, config.GENERATION_DRAFTS_PATH):
            for legacy in (config.DATASET_PATH, config.DRAFTS_PATH):
                self.assertNotEqual(ordinary.absolute(), legacy.absolute())


class OrdinarySourceRaceHoldTests(unittest.TestCase):
    def test_replacement_at_source_boundary_fails_before_any_read_or_dispatch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "approved.jsonl"
            replacement = root / "replacement.jsonl"
            drafts = root / "drafts.jsonl"
            source.write_text(json.dumps({**valid_record(), "text": "ordinary"}), encoding="utf-8")
            replacement.write_text(json.dumps({**valid_record(split="test"), "text": "sentinel"}), encoding="utf-8")
            drafts.write_text("", encoding="utf-8")
            original_stat = Path.stat
            replaced = []

            def replace_between_checks_and_read(path, *args, **kwargs):
                result = original_stat(path, *args, **kwargs)
                if path == drafts and not replaced:
                    os.replace(replacement, source)
                    replaced.append(True)
                return result

            with (
                patch.object(ordinary_sources, "GENERATION_APPROVED_PATH", source),
                patch.object(ordinary_sources, "GENERATION_DRAFTS_PATH", drafts),
                patch.object(Path, "stat", replace_between_checks_and_read),
                patch.object(Path, "open", side_effect=AssertionError("source read")),
                patch.object(builtins, "open", side_effect=AssertionError("source read")),
                patch.object(io, "open", side_effect=AssertionError("source read")),
                patch.object(os, "open", side_effect=AssertionError("source read or write")),
                patch.object(generator.requests, "get", side_effect=AssertionError("contacted model")),
                patch.object(generator.requests, "post", side_effect=AssertionError("dispatched")),
                patch.object(runner, "check_ollama_connection", side_effect=AssertionError("contacted model")),
            ):
                for operation in (
                    ordinary_sources.ordinary_source_paths,
                    manager.load_existing_counts,
                    manager.calculate_generation_plan,
                    manager.print_generation_plan,
                    quality.load_existing_messages,
                    lambda: generator.generate_examples("ask_salary", "english", 1),
                    lambda: generator.save_drafts([{**valid_record(), "text": "draft"}]),
                    lambda: runner.run_generation(["ask_salary"], ["train"]),
                ):
                    with self.subTest(operation=operation), self.assertRaisesRegex(
                        RuntimeError, "race-safe"
                    ):
                        operation()
            self.assertEqual(replaced, [True])


class OrdinarySourceIsolationTests(unittest.TestCase):
    def setUp(self):
        unsafe_test_only = patch.object(
            ordinary_sources, "_require_race_safe_source_handling", return_value=None
        )
        unsafe_test_only.start()
        self.addCleanup(unsafe_test_only.stop)
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        root = Path(self.temporary_directory.name)
        self.approved = root / "approved.jsonl"
        self.drafts = root / "drafts.jsonl"
        self.mixed = root / "legacy_mixed.jsonl"
        self.legacy_drafts = root / "legacy_drafts.jsonl"
        self.protected = root / "protected.jsonl"
        self.manifest = root / "protected_manifest.json"
        self.approved.write_text(
            json.dumps({**valid_record(), "text": "ordinary approved"}) + "\n",
            encoding="utf-8",
        )
        self.drafts.write_text("", encoding="utf-8")
        for path in (self.mixed, self.legacy_drafts, self.protected, self.manifest):
            path.write_text(
                json.dumps({**valid_record(split="test"), "text": "protected sentinel"}),
                encoding="utf-8",
            )
        for name, value in (
            ("GENERATION_APPROVED_PATH", self.approved),
            ("GENERATION_DRAFTS_PATH", self.drafts),
        ):
            source_patch = patch.object(ordinary_sources, name, value)
            source_patch.start()
            self.addCleanup(source_patch.stop)
        draft_patch = patch.object(generator, "GENERATION_DRAFTS_PATH", self.drafts)
        draft_patch.start()
        self.addCleanup(draft_patch.stop)

    def test_planning_reporting_duplicate_checks_and_writes_never_open_mixed_sources(self):
        original_open = Path.open
        original_builtin_open = builtins.open
        original_io_open = io.open
        original_os_open = os.open
        allowed = {self.approved, self.drafts}

        def check_path(path):
            if not isinstance(path, int) and Path(path) not in allowed:
                raise AssertionError(f"Unexpected source opened: {path}")

        def guarded_path_open(path, *args, **kwargs):
            check_path(path)
            return original_open(path, *args, **kwargs)

        def guarded_builtin_open(path, *args, **kwargs):
            check_path(path)
            return original_builtin_open(path, *args, **kwargs)

        def guarded_os_open(path, *args, **kwargs):
            check_path(path)
            return original_os_open(path, *args, **kwargs)

        def guarded_io_open(path, *args, **kwargs):
            check_path(path)
            return original_io_open(path, *args, **kwargs)

        example = {
            "text": "What is the typical salary?",
            "intent": "ask_salary",
            "language": "english",
            "slots": [],
        }
        response = Mock()
        response.json.return_value = {"message": {"content": json.dumps({"examples": [example]})}}
        task = {
            "intent": "ask_salary", "language": "english",
            "split": "validation", "missing": 1,
        }
        with (
            patch.object(Path, "open", guarded_path_open),
            patch.object(builtins, "open", guarded_builtin_open),
            patch.object(io, "open", guarded_io_open),
            patch.object(os, "open", guarded_os_open),
            patch.object(config, "DATASET_PATH", self.mixed),
            patch.object(config, "DRAFTS_PATH", self.legacy_drafts),
            patch.object(manager, "PROTECTED_TEST_PATH", self.protected),
            patch.object(manager, "TEST_MANIFEST_PATH", self.manifest),
            patch.object(manager, "DATASET_PATH", self.mixed, create=True),
            patch.object(manager, "DRAFTS_PATH", self.legacy_drafts, create=True),
            patch.object(quality, "DATASET_PATH", self.mixed, create=True),
            patch.object(quality, "DRAFTS_PATH", self.legacy_drafts, create=True),
            patch.object(generator, "DATASET_PATH", self.mixed, create=True),
            patch.object(generator, "DRAFTS_PATH", self.legacy_drafts, create=True),
            patch.object(manager, "calculate_test_set_status", side_effect=AssertionError),
            patch.object(generator.requests, "post", return_value=response) as post,
            patch.object(runner, "calculate_generation_plan", return_value=[task]),
            patch.object(runner, "check_ollama_connection", return_value=True),
            patch("builtins.print"),
        ):
            self.assertEqual(manager.load_existing_counts()[("ask_salary", "english", "train")], 1)
            manager.calculate_generation_plan()
            manager.print_generation_plan()
            self.assertEqual(quality.load_existing_messages(), {"ordinary approved"})
            self.assertEqual(generator.generate_examples("ask_salary", "english", 1), [example])
            runner.run_generation(["ask_salary"], ["validation"])
            self.assertEqual(post.call_count, 2)
            self.assertEqual(
                quality.load_existing_messages(),
                {"ordinary approved", "what is the typical salary?"},
            )
            self.assertEqual(manager.load_existing_counts()[("ask_salary", "english", "validation")], 1)
        self.assertIn(example["text"], self.drafts.read_text(encoding="utf-8"))

    def test_missing_source_fails_before_read_or_dispatch(self):
        self.approved.unlink()
        with (
            patch.object(Path, "open", side_effect=AssertionError("opened a source")),
            patch.object(generator.requests, "post", side_effect=AssertionError("dispatched")),
            patch.object(runner, "check_ollama_connection", side_effect=AssertionError("contacted model")),
        ):
            with self.assertRaisesRegex(FileNotFoundError, "non-test generation source"):
                manager.calculate_generation_plan()
            with self.assertRaisesRegex(FileNotFoundError, "non-test generation source"):
                quality.load_existing_messages()
            with self.assertRaisesRegex(FileNotFoundError, "non-test generation source"):
                generator.generate_examples("ask_salary", "english", 1)
            with self.assertRaisesRegex(FileNotFoundError, "non-test generation source"):
                runner.run_generation(["ask_salary"], ["train"])

    def test_missing_draft_source_is_not_silently_treated_as_empty(self):
        self.drafts.unlink()
        with patch.object(Path, "open", side_effect=AssertionError("opened a source")):
            with self.assertRaisesRegex(FileNotFoundError, "non-test generation source"):
                manager.load_existing_counts()
            with self.assertRaisesRegex(FileNotFoundError, "non-test generation source"):
                quality.load_existing_messages()

    def test_removed_source_after_validation_is_not_treated_as_empty(self):
        source_paths = ordinary_sources.ordinary_source_paths

        def remove_after_validation():
            paths = source_paths()
            self.approved.unlink()
            return paths

        with patch.object(manager, "ordinary_source_paths", side_effect=remove_after_validation):
            with self.assertRaises(FileNotFoundError):
                manager.load_existing_counts()

    def test_removed_draft_is_not_recreated_by_append(self):
        def remove_after_loading():
            self.drafts.unlink()
            return set()

        with patch.object(generator, "load_existing_messages", side_effect=remove_after_loading):
            with self.assertRaises(FileNotFoundError):
                generator.save_drafts([{**valid_record(), "text": "new draft"}])
        self.assertFalse(self.drafts.exists())

    def test_missing_message_is_not_silently_ignored_for_duplicate_checks(self):
        self.approved.write_text(json.dumps(valid_record()) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Missing message"):
            quality.load_existing_messages()

    def test_hard_link_to_mixed_input_is_rejected_without_opening_it(self):
        self.approved.unlink()
        try:
            os.link(self.mixed, self.approved)
        except OSError as error:
            self.skipTest(f"Hard links unavailable: {error}")
        with patch.object(Path, "open", side_effect=AssertionError("opened a source")):
            with self.assertRaisesRegex(ValueError, "hard links"):
                manager.load_existing_counts()
            with self.assertRaisesRegex(ValueError, "hard links"):
                quality.load_existing_messages()

    def test_symbolic_link_to_mixed_input_is_rejected_without_opening_it(self):
        self.approved.unlink()
        try:
            self.approved.symlink_to(self.mixed)
        except OSError as error:
            self.skipTest(f"Symbolic links unavailable: {error}")
        with patch.object(Path, "open", side_effect=AssertionError("opened a source")):
            with self.assertRaisesRegex(ValueError, "unlinked file"):
                manager.load_existing_counts()
            with self.assertRaisesRegex(ValueError, "unlinked file"):
                quality.load_existing_messages()

    def test_resolved_path_alias_is_rejected_without_opening_it(self):
        original_resolve = Path.resolve

        def redirected(path, *args, **kwargs):
            if path == self.approved:
                return self.mixed
            return original_resolve(path, *args, **kwargs)

        with (
            patch.object(Path, "resolve", redirected),
            patch.object(Path, "open", side_effect=AssertionError("opened a source")),
        ):
            with self.assertRaisesRegex(ValueError, "unlinked file"):
                manager.load_existing_counts()
            with self.assertRaisesRegex(ValueError, "unlinked file"):
                quality.load_existing_messages()

    def test_invalid_split_fails_closed_in_both_readers_and_writer(self):
        self.approved.write_text(
            json.dumps({**valid_record(split="test"), "text": "synthetic"}) + "\n",
            encoding="utf-8",
        )
        for read in (manager.load_existing_counts, quality.load_existing_messages):
            with self.subTest(read=read.__name__), self.assertRaisesRegex(ValueError, "Unsupported split"):
                read()
        self.approved.write_text("", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Draft split"):
            generator.save_drafts([{**valid_record(split="test"), "text": "synthetic"}])
        self.assertEqual(self.drafts.read_text(encoding="utf-8"), "")


if __name__ == "__main__":
    unittest.main()
