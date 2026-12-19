import unittest
from datetime import datetime, timezone

from pydantic import ValidationError

from src.data.test_curation.schemas import TestCandidate


def candidate(comparison_type, slots):
    return TestCandidate(
        candidate_id="candidate-1",
        target_intent="compare_paths",
        target_language="english",
        target_comparison_type=comparison_type,
        text="A B C D",
        slots=[
            {"name": name, "value": value}
            for name, value in slots
        ],
        author="reviewer",
        created_at=datetime.now(timezone.utc),
        source="manual",
        human_authored=True,
        candidate_sha256="0" * 64,
    )


class TestCandidateComparisonSlotTests(unittest.TestCase):
    def test_non_compare_paths_behavior_is_preserved(self):
        candidate_instance = TestCandidate(
            candidate_id="candidate-1",
            target_intent="ask_salary",
            target_language="english",
            target_comparison_type=None,
            text="A B",
            slots=[
                {"name": "major", "value": "A"},
                {"name": "major", "value": "B"},
            ],
            author="reviewer",
            created_at=datetime.now(timezone.utc),
            source="manual",
            human_authored=True,
            candidate_sha256="0" * 64,
        )

        self.assertIsInstance(candidate_instance, TestCandidate)

    def test_all_six_valid_comparison_mappings(self):
        valid_mappings = {
            "major_major": [("major", "A"), ("major", "B")],
            "job_job": [
                ("job_title", "A"),
                ("job_title", "B"),
            ],
            "major_job": [
                ("major", "A"),
                ("job_title", "B"),
            ],
            "industry_industry": [
                ("industry", "A"),
                ("industry", "B"),
            ],
            "industry_job": [
                ("industry", "A"),
                ("job_title", "B"),
            ],
            "industry_major": [
                ("industry", "A"),
                ("major", "B"),
            ],
        }

        for comparison_type, slots in valid_mappings.items():
            with self.subTest(comparison_type=comparison_type):
                self.assertIsInstance(
                    candidate(comparison_type, slots),
                    TestCandidate,
                )

    def test_missing_slots_are_rejected(self):
        missing_mappings = {
            "major_major": [("major", "A")],
            "job_job": [("job_title", "A")],
            "major_job": [("major", "A")],
            "industry_industry": [("industry", "A")],
            "industry_job": [("industry", "A")],
            "industry_major": [("industry", "A")],
        }

        for comparison_type, slots in missing_mappings.items():
            with self.subTest(comparison_type=comparison_type):
                with self.assertRaises(ValidationError):
                    candidate(comparison_type, slots)

    def test_extra_slots_are_rejected(self):
        valid_mappings = {
            "major_major": [("major", "A"), ("major", "B")],
            "job_job": [
                ("job_title", "A"),
                ("job_title", "B"),
            ],
            "major_job": [
                ("major", "A"),
                ("job_title", "B"),
            ],
            "industry_industry": [
                ("industry", "A"),
                ("industry", "B"),
            ],
            "industry_job": [
                ("industry", "A"),
                ("job_title", "B"),
            ],
            "industry_major": [
                ("industry", "A"),
                ("major", "B"),
            ],
        }

        for comparison_type, slots in valid_mappings.items():
            with self.subTest(comparison_type=comparison_type):
                with self.assertRaises(ValidationError):
                    candidate(
                        comparison_type,
                        slots + [("major", "C")],
                    )

    def test_wrong_type_slots_are_rejected(self):
        wrong_mappings = {
            "major_major": [
                ("major", "A"),
                ("job_title", "B"),
            ],
            "job_job": [
                ("job_title", "A"),
                ("major", "B"),
            ],
            "major_job": [
                ("major", "A"),
                ("major", "B"),
            ],
            "industry_industry": [
                ("industry", "A"),
                ("major", "B"),
            ],
            "industry_job": [
                ("industry", "A"),
                ("major", "B"),
            ],
            "industry_major": [
                ("industry", "A"),
                ("job_title", "B"),
            ],
        }

        for comparison_type, slots in wrong_mappings.items():
            with self.subTest(comparison_type=comparison_type):
                with self.assertRaises(ValidationError):
                    candidate(comparison_type, slots)


if __name__ == "__main__":
    unittest.main()
