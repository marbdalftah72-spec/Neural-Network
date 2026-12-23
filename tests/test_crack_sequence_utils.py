"""Unit tests for src/crack_sequence_utils.py (standard library only).

Run from the repository root:
    python -m unittest discover -s tests -v
"""

import os
import sys
import unittest

sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "..", "src")
)

from crack_sequence_utils import (  # noqa: E402
    OFFICIAL_SPLIT_COUNTS,
    format_metrics_summary,
    positive_class_weight,
    sequence_shape,
    verify_split_counts,
)


class TestSequenceShape(unittest.TestCase):
    def test_official_shape(self):
        self.assertEqual(sequence_shape(64, 3), (64, 192))

    def test_invalid_size_rejected(self):
        with self.assertRaises(ValueError):
            sequence_shape(0)


class TestSplitCounts(unittest.TestCase):
    def test_official_split_accepted(self):
        self.assertEqual(
            verify_split_counts(dict(OFFICIAL_SPLIT_COUNTS)),
            OFFICIAL_SPLIT_COUNTS,
        )

    def test_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            verify_split_counts({"train": 1, "val": 2, "test": 3})


class TestClassWeight(unittest.TestCase):
    def test_training_split_weight(self):
        self.assertAlmostEqual(
            positive_class_weight(46448, 19666), 46448 / 19666
        )

    def test_zero_count_rejected(self):
        with self.assertRaises(ValueError):
            positive_class_weight(10, 0)


class TestMetricsSummary(unittest.TestCase):
    def test_fixed_order_and_format(self):
        line = format_metrics_summary(
            "LSTM", {"roc_auc": 0.9448, "accuracy": 0.9138, "f1": 0.8456}
        )
        self.assertEqual(
            line, "LSTM: accuracy=0.9138 f1=0.8456 roc_auc=0.9448"
        )


if __name__ == "__main__":
    unittest.main()
