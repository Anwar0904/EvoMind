import unittest

import numpy as np
import pandas as pd

from backend.evaluation.metrics import evaluate_classification


class ClassificationMetricsTests(unittest.TestCase):
    def test_known_scores(self):
        actual = pd.Series([0, 0, 1, 1])
        predicted = pd.Series([0, 1, 1, 1])

        result = evaluate_classification(actual, predicted)

        self.assertAlmostEqual(result["accuracy"], 0.75)
        self.assertAlmostEqual(result["f1_macro"], 11 / 15)

    def test_perfect_predictions(self):
        actual = pd.Series([0, 0, 1, 1])
        result = evaluate_classification(actual, actual.copy())

        self.assertEqual(result["accuracy"], 1.0)
        self.assertEqual(result["f1_macro"], 1.0)

    def test_single_predicted_class_is_allowed(self):
        actual = pd.Series([0, 0, 1, 1])
        predicted = pd.Series([0, 0, 0, 0])

        result = evaluate_classification(actual, predicted)

        self.assertAlmostEqual(result["accuracy"], 0.5)
        self.assertAlmostEqual(result["f1_macro"], 1 / 3)

    def test_multiclass_text_labels(self):
        actual = pd.Series(["A", "B", "C", "A", "B", "C"])
        predicted = pd.Series(["A", "B", "C", "A", "C", "B"])

        result = evaluate_classification(actual, predicted)

        self.assertAlmostEqual(result["accuracy"], 2 / 3)
        self.assertAlmostEqual(result["f1_macro"], 2 / 3)

    def test_misaligned_indexes_rejected(self):
        actual = pd.Series([0, 0, 1, 1])
        predicted = pd.Series([0, 0, 1, 1], index=[3, 2, 1, 0])

        with self.assertRaisesRegex(ValueError, "indexes"):
            evaluate_classification(actual, predicted)

    def test_length_mismatch_rejected(self):
        with self.assertRaisesRegex(ValueError, "lengths"):
            evaluate_classification(
                pd.Series([0, 0, 1, 1]),
                pd.Series([0, 1]),
            )

    def test_unknown_predicted_class_rejected(self):
        with self.assertRaisesRegex(ValueError, "absent"):
            evaluate_classification(
                pd.Series([0, 0, 1, 1]),
                pd.Series([0, 0, 1, 2]),
            )

    def test_missing_prediction_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_classification(
                pd.Series([0, 0, 1, 1]),
                pd.Series([0, np.nan, 1, 1]),
            )

    def test_empty_inputs_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_classification(
                pd.Series(dtype="int64"),
                pd.Series(dtype="int64"),
            )

    def test_original_labels_unchanged(self):
        actual = pd.Series([0, 0, 1, 1], name="actual")
        predicted = pd.Series([0, 1, 1, 1], name="predicted")
        actual_before = actual.copy(deep=True)
        predicted_before = predicted.copy(deep=True)

        evaluate_classification(actual, predicted)

        pd.testing.assert_series_equal(actual, actual_before)
        pd.testing.assert_series_equal(predicted, predicted_before)


if __name__ == "__main__":
    unittest.main()