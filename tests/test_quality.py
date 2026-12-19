import unittest

from src.data.generation import quality


class DirectComparisonQualityTests(unittest.TestCase):
    def test_existing_arabic_and_english_patterns_remain_valid(self):
        self.assertEqual(
            quality.validate_direct_comparison(
                "الفرق بين هندسة البرمجيات وعلوم الحاسوب؟"
            ),
            [],
        )
        self.assertEqual(
            quality.validate_direct_comparison(
                "Which is better, Accounting or Marketing?"
            ),
            [],
        )

    def test_rejects_punctuation_only_first_alternative(self):
        text = "أي تخصص أفضل: أو علوم الحاسوب؟"
        example = {
            "text": text,
            "intent": "compare_paths",
            "language": "formal_arabic",
            "slots": [
                {"name": "major", "value": ":"},
                {"name": "major", "value": "علوم الحاسوب"},
            ],
        }

        errors = quality.validate_generated_batch(
            [example],
            expected_intent="compare_paths",
            expected_language="formal_arabic",
            expected_count=1,
            comparison_type="major_major",
        )

        self.assertTrue(
            any("direct comparison" in error for error in errors)
        )

    def test_rejects_arabic_punctuation_as_fake_alternatives(self):
        cases = [
            ("أي تخصص أفضل: ، أو علوم الحاسوب؟", "،"),
            ("أي تخصص أفضل: ؛ أو علوم الحاسوب؟", "؛"),
        ]

        for text, punctuation in cases:
            with self.subTest(text=text):
                example = {
                    "text": text,
                    "intent": "compare_paths",
                    "language": "formal_arabic",
                    "slots": [
                        {"name": "major", "value": punctuation},
                        {"name": "major", "value": "علوم الحاسوب"},
                    ],
                }

                errors = quality.validate_generated_batch(
                    [example],
                    expected_intent="compare_paths",
                    expected_language="formal_arabic",
                    expected_count=1,
                    comparison_type="major_major",
                )

                self.assertTrue(
                    any("direct comparison" in error for error in errors)
                )

    def test_rejects_partial_slots_against_actual_alternatives(self):
        text = "أي تخصص أفضل: هندسة البرمجيات أو علوم الحاسوب؟"
        example = {
            "text": text,
            "intent": "compare_paths",
            "language": "formal_arabic",
            "slots": [
                {"name": "major", "value": "هندسة"},
                {"name": "major", "value": "علوم"},
            ],
        }

        errors = quality.validate_generated_batch(
            [example],
            expected_intent="compare_paths",
            expected_language="formal_arabic",
            expected_count=1,
            comparison_type="major_major",
        )

        self.assertTrue(
            any("comparison alternatives" in error for error in errors)
        )

    def test_rejects_mixed_slots_matching_the_same_alternative(self):
        text = "أي قطاع أفضل: قطاع البنوك أو مهنة المحاسب؟"
        example = {
            "text": text,
            "intent": "compare_paths",
            "language": "formal_arabic",
            "slots": [
                {"name": "industry", "value": "قطاع البنوك"},
                {"name": "job_title", "value": "قطاع البنوك"},
            ],
        }

        errors = quality.validate_generated_batch(
            [example],
            expected_intent="compare_paths",
            expected_language="formal_arabic",
            expected_count=1,
            comparison_type="industry_job",
        )

        self.assertTrue(
            any("comparison alternatives" in error for error in errors)
        )

    def test_rejects_extra_same_type_slot_assignment(self):
        text = "أي تخصص أفضل: هندسة البرمجيات أو علوم الحاسوب؟"
        example = {
            "text": text,
            "intent": "compare_paths",
            "language": "formal_arabic",
            "slots": [
                {"name": "major", "value": "هندسة البرمجيات"},
                {"name": "major", "value": "علوم الحاسوب"},
                {"name": "major", "value": "هندسة البرمجيات"},
            ],
        }

        errors = quality.validate_generated_batch(
            [example],
            expected_intent="compare_paths",
            expected_language="formal_arabic",
            expected_count=1,
            comparison_type="major_major",
        )

        self.assertTrue(
            any("comparison alternatives" in error for error in errors)
        )

    def test_rejects_missing_same_type_slot_assignment(self):
        text = "أي تخصص أفضل: هندسة البرمجيات أو علوم الحاسوب؟"
        example = {
            "text": text,
            "intent": "compare_paths",
            "language": "formal_arabic",
            "slots": [
                {"name": "major", "value": "هندسة البرمجيات"},
            ],
        }

        errors = quality.validate_generated_batch(
            [example],
            expected_intent="compare_paths",
            expected_language="formal_arabic",
            expected_count=1,
            comparison_type="major_major",
        )

        self.assertTrue(
            any("comparison alternatives" in error for error in errors)
        )

    def test_rejects_missing_alternative_assignment(self):
        text = "أي قطاع أفضل: قطاع البنوك أو مهنة المحاسب؟"
        example = {
            "text": text,
            "intent": "compare_paths",
            "language": "formal_arabic",
            "slots": [
                {"name": "industry", "value": "قطاع البنوك"},
                {"name": "job_title", "value": "قطاع"},
            ],
        }

        errors = quality.validate_generated_batch(
            [example],
            expected_intent="compare_paths",
            expected_language="formal_arabic",
            expected_count=1,
            comparison_type="industry_job",
        )

        self.assertTrue(
            any("comparison alternatives" in error for error in errors)
        )

    def test_rejects_wrong_comparison_type_slot_assignment(self):
        text = "أي قطاع أفضل: قطاع البنوك أو مهنة المحاسب؟"
        example = {
            "text": text,
            "intent": "compare_paths",
            "language": "formal_arabic",
            "slots": [
                {"name": "major", "value": "قطاع البنوك"},
                {"name": "industry", "value": "مهنة المحاسب"},
            ],
        }

        errors = quality.validate_generated_batch(
            [example],
            expected_intent="compare_paths",
            expected_language="formal_arabic",
            expected_count=1,
            comparison_type="industry_job",
        )

        self.assertTrue(
            any("comparison alternatives" in error for error in errors)
        )

    def test_valid_arabic_choice_examples(self):
        examples = [
            (
                "major_major",
                "أي تخصص أفضل: هندسة البرمجيات أو علوم الحاسوب؟",
                [
                    ("major", "هندسة البرمجيات"),
                    ("major", "علوم الحاسوب"),
                ],
            ),
            (
                "industry_industry",
                "أي قطاع أفضل: قطاع البنوك أو قطاع التكنولوجيا؟",
                [
                    ("industry", "قطاع البنوك"),
                    ("industry", "قطاع التكنولوجيا"),
                ],
            ),
            (
                "industry_job",
                "أي قطاع أفضل: قطاع البنوك أو مهنة المحاسب؟",
                [
                    ("industry", "قطاع البنوك"),
                    ("job_title", "مهنة المحاسب"),
                ],
            ),
        ]

        for comparison_type, text, slots in examples:
            with self.subTest(comparison_type=comparison_type):
                example = {
                    "text": text,
                    "intent": "compare_paths",
                    "language": "formal_arabic",
                    "slots": [
                        {"name": name, "value": value}
                        for name, value in slots
                    ],
                }

                errors = quality.validate_generated_batch(
                    [example],
                    expected_intent="compare_paths",
                    expected_language="formal_arabic",
                    expected_count=1,
                    comparison_type=comparison_type,
                )

                self.assertEqual(errors, [])

    def test_industry_job_accepts_both_mention_orders(self):
        cases = [
            (
                "أي قطاع أفضل: قطاع البنوك أو مهنة المحاسب؟",
                [
                    ("industry", "قطاع البنوك"),
                    ("job_title", "مهنة المحاسب"),
                ],
            ),
            (
                "أي قطاع أفضل: مهنة المحاسب أو قطاع البنوك؟",
                [
                    ("job_title", "مهنة المحاسب"),
                    ("industry", "قطاع البنوك"),
                ],
            ),
        ]

        for text, slots in cases:
            with self.subTest(text=text):
                example = {
                    "text": text,
                    "intent": "compare_paths",
                    "language": "formal_arabic",
                    "slots": [
                        {"name": name, "value": value}
                        for name, value in slots
                    ],
                }

                errors = quality.validate_generated_batch(
                    [example],
                    expected_intent="compare_paths",
                    expected_language="formal_arabic",
                    expected_count=1,
                    comparison_type="industry_job",
                )

                self.assertEqual(errors, [])

    def test_industry_major_accepts_both_mention_orders(self):
        cases = [
            (
                "أي قطاع أفضل: قطاع البنوك أو هندسة البرمجيات؟",
                [
                    ("industry", "قطاع البنوك"),
                    ("major", "هندسة البرمجيات"),
                ],
            ),
            (
                "أي قطاع أفضل: هندسة البرمجيات أو قطاع البنوك؟",
                [
                    ("major", "هندسة البرمجيات"),
                    ("industry", "قطاع البنوك"),
                ],
            ),
        ]

        for text, slots in cases:
            with self.subTest(text=text):
                example = {
                    "text": text,
                    "intent": "compare_paths",
                    "language": "formal_arabic",
                    "slots": [
                        {"name": name, "value": value}
                        for name, value in slots
                    ],
                }

                errors = quality.validate_generated_batch(
                    [example],
                    expected_intent="compare_paths",
                    expected_language="formal_arabic",
                    expected_count=1,
                    comparison_type="industry_major",
                )

                self.assertEqual(errors, [])

    def test_all_six_comparison_types_with_exact_slot_values(self):
        cases = [
            (
                "major_major",
                "Which is better, Software Engineering or Computer Science?",
                "english",
                [
                    ("major", "Software Engineering"),
                    ("major", "Computer Science"),
                ],
            ),
            (
                "job_job",
                "Which is better, Software Engineer or Data Analyst?",
                "english",
                [
                    ("job_title", "Software Engineer"),
                    ("job_title", "Data Analyst"),
                ],
            ),
            (
                "major_job",
                "Which is better, Computer Science or Software Engineer?",
                "english",
                [
                    ("major", "Computer Science"),
                    ("job_title", "Software Engineer"),
                ],
            ),
            (
                "industry_industry",
                "Which is better, Healthcare or Education?",
                "english",
                [
                    ("industry", "Healthcare"),
                    ("industry", "Education"),
                ],
            ),
            (
                "industry_job",
                "Which is better, Banking or Accountant?",
                "english",
                [
                    ("industry", "Banking"),
                    ("job_title", "Accountant"),
                ],
            ),
            (
                "industry_major",
                "Which is better, Technology or Computer Science?",
                "english",
                [
                    ("industry", "Technology"),
                    ("major", "Computer Science"),
                ],
            ),
        ]

        for comparison_type, text, language, slots in cases:
            with self.subTest(comparison_type=comparison_type):
                example = {
                    "text": text,
                    "intent": "compare_paths",
                    "language": language,
                    "slots": [
                        {"name": name, "value": value}
                        for name, value in slots
                    ],
                }

                errors = quality.validate_generated_batch(
                    [example],
                    expected_intent="compare_paths",
                    expected_language=language,
                    expected_count=1,
                    comparison_type=comparison_type,
                )

                self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main()
