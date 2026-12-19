import json
import tempfile
import unittest
from pathlib import Path

from src.data.validate_drafts import audit_drafts


def draft_record(language, text="Hello"):
    return {
        "text": text,
        "intent": "ask_salary",
        "language": language,
        "slots": [],
        "split": "train",
    }


class MalformedLanguageDraftTests(unittest.TestCase):
    def audit_records(self, records):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            drafts_path = root / "drafts.jsonl"
            approved_path = root / "approved.jsonl"

            drafts_path.write_text(
                "\n".join(json.dumps(record) for record in records) + "\n",
                encoding="utf-8",
            )
            approved_path.write_text("", encoding="utf-8")

            return audit_drafts(drafts_path, approved_path)

    def test_malformed_language_values_are_invalid_not_crashes(self):
        malformed_languages = [[], None, 1, {}]
        records = [
            draft_record(language)
            for language in malformed_languages
        ]

        result = self.audit_records(records)

        self.assertEqual(result["total_records"], 4)
        self.assertEqual(result["valid_records"], 0)
        self.assertEqual(result["invalid_records"], 4)
        self.assertIn(
            "unsupported_language",
            result["errors_by_category"],
        )
        self.assertTrue(
            any(
                "Unsupported language" in message
                for _, message in result["errors_by_category"][
                    "unsupported_language"
                ]
            )
        )

    def test_valid_language_string_preserves_existing_behavior(self):
        result = self.audit_records([draft_record("english")])

        self.assertEqual(result["total_records"], 1)
        self.assertEqual(result["valid_records"], 1)
        self.assertEqual(result["invalid_records"], 0)
        self.assertEqual(result["status"], "PASS")

    def test_mixed_languages_preserve_accurate_counts(self):
        records = [
            draft_record("english", "Valid English"),
            draft_record(["english"], "Malformed list"),
            draft_record(None, "Malformed null"),
            draft_record(1, "Malformed number"),
            draft_record({}, "Malformed object"),
        ]

        result = self.audit_records(records)

        self.assertEqual(result["total_records"], 5)
        self.assertEqual(result["valid_records"], 1)
        self.assertEqual(result["invalid_records"], 4)
        self.assertIn(
            "unsupported_language",
            result["errors_by_category"],
        )
        self.assertTrue(
            any(
                "Unsupported language" in message
                for _, message in result["errors_by_category"][
                    "unsupported_language"
                ]
            )
        )


class MissingFileAuditTests(unittest.TestCase):
    def audit_paths(self, drafts_exists, approved_exists):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            drafts_path = root / "drafts.jsonl"
            approved_path = root / "approved.jsonl"

            if drafts_exists:
                drafts_path.write_text(
                    json.dumps(draft_record("english")) + "\n",
                    encoding="utf-8",
                )

            if approved_exists:
                approved_path.write_text("", encoding="utf-8")

            return audit_drafts(drafts_path, approved_path)

    def test_missing_draft_file_is_file_error_not_valid_record(self):
        result = self.audit_paths(
            drafts_exists=False,
            approved_exists=True,
        )

        self.assertEqual(result["total_records"], 0)
        self.assertEqual(result["valid_records"], 0)
        self.assertEqual(result["invalid_records"], 0)
        self.assertEqual(result["status"], "NEEDS FIX")
        self.assertIn("json", result["errors_by_category"])
        self.assertEqual(
            result["errors_by_category"]["json"][0][0],
            0,
        )

    def test_missing_approved_file_preserves_draft_counts(self):
        result = self.audit_paths(
            drafts_exists=True,
            approved_exists=False,
        )

        self.assertEqual(result["total_records"], 1)
        self.assertEqual(result["valid_records"], 1)
        self.assertEqual(result["invalid_records"], 0)
        self.assertEqual(result["status"], "NEEDS FIX")
        self.assertIn("approved_data", result["errors_by_category"])
        self.assertEqual(
            result["errors_by_category"]["approved_data"][0][0],
            0,
        )

    def test_both_files_present_and_valid(self):
        result = self.audit_paths(
            drafts_exists=True,
            approved_exists=True,
        )

        self.assertEqual(result["total_records"], 1)
        self.assertEqual(result["valid_records"], 1)
        self.assertEqual(result["invalid_records"], 0)
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["errors_by_category"], {})


if __name__ == "__main__":
    unittest.main()
