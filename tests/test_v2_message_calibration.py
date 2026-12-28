"""Synthetic arithmetic fixtures only. These examples have no dataset or policy standing."""

import hashlib
import json
import unittest
from unittest.mock import patch

from src.data.generation.v2_messages.calibration import calibrate


class SyntheticCalibrationTests(unittest.TestCase):
    def setUp(self):
        self.review = dict(
            version="scnlu-v2-near-pairs-v1", split="train", snapshot_sha256="a" * 64,
            reviewer="unit-test-only", pairs=[
                dict(pair_id=str(i), existing=a, candidate=b, duplicate=label)
                for i, (a, b, label) in enumerate((
                    ("aaaa", "aaab", True), ("abcd", "wxyz", True),
                    ("cccc", "cccd", False), ("mnop", "qrst", False),
                    ("أمل", "امل", True), ("same", "same", True),
                ))
            ],
        )

    def measure(self, thresholds=(0.75, 0.9)):
        raw = json.dumps(self.review).encode()
        return calibrate(raw, approved_sha256=hashlib.sha256(raw).hexdigest(), thresholds=thresholds)

    def test_known_confusion_matrices_and_mandatory_exclusions(self):
        with patch("builtins.open", side_effect=AssertionError("unexpected file access")):
            report = self.measure()
        self.assertEqual(report.excluded_mandatory_duplicates, 2)
        low, high = report.measurements
        self.assertEqual((low.true_positives, low.true_negatives, low.false_positives, low.false_negatives),
                         (1, 1, 1, 1))
        self.assertEqual((low.false_positive_rate, low.false_negative_rate), (0.5, 0.5))
        self.assertEqual((high.false_positive_rate, high.false_negative_rate), (0, 1))

    def test_mismatched_review_rejected_before_parsing(self):
        with patch("src.data.generation.v2_messages.calibration.strict_json") as parse:
            with self.assertRaises(ValueError):
                calibrate(b"invalid", approved_sha256="0" * 64, thresholds=(0.75,))
            parse.assert_not_called()

    def test_reject_unreviewed_splits_and_bad_labels(self):
        for split in ("test", "draft", "unknown", "synthetic_test"):
            self.review["split"] = split
            with self.assertRaises(ValueError):
                self.measure()
        self.review["split"] = "validation"
        self.review["pairs"][0]["duplicate"] = 1
        with self.assertRaises(ValueError):
            self.measure()

    def test_degenerate_or_repeated_pairs(self):
        pairs = self.review["pairs"]
        pairs.append(dict(pair_id="reverse", existing="aaab", candidate="aaaa", duplicate=False))
        with self.assertRaisesRegex(ValueError, "repeated"):
            self.measure()
        self.review["pairs"] = pairs[:2]
        with self.assertRaisesRegex(ValueError, "Both labels"):
            self.measure()

    def test_no_default_or_unbounded_thresholds(self):
        for thresholds in ((), (0.0,), (1.1,), (float("nan"),), (True,), (0.2, 0.2)):
            with self.subTest(thresholds=thresholds), self.assertRaises(ValueError):
                self.measure(thresholds)
