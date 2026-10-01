import unittest

import numpy as np
import pandas as pd

from backend.ml.data_validation import validate_classification_inputs


class ClassificationInputTests(unittest.TestCase):
    def setUp(self):
        self.X = pd.DataFrame({"age": [22, 30, 40, 50]})
        self.y = pd.Series([0, 0, 1, 1], name="outcome")

    def assert_rule(self, X, y, rule):
        errors = validate_classification_inputs(X, y)
        self.assertTrue(
            any(error["rule"] == rule for error in errors),
            errors,
        )

    def test_valid_numeric_labels(self):
        self.assertEqual(
            validate_classification_inputs(self.X, self.y), []
        )

    def test_valid_text_and_boolean_labels(self):
        for labels in (
            ["no", "no", "yes", "yes"],
            [False, False, True, True],
        ):
            with self.subTest(labels=labels):
                y = pd.Series(labels, name="outcome")
                self.assertEqual(
                    validate_classification_inputs(self.X, y), []
                )

    def test_wrong_container_types(self):
        self.assert_rule(self.X.to_numpy(), self.y, "type")
        self.assert_rule(self.X, self.y.tolist(), "type")

    def test_empty_inputs(self):
        self.assert_rule(
            pd.DataFrame(),
            pd.Series(dtype="int64"),
            "empty",
        )

    def test_row_count_mismatch(self):
        self.assert_rule(self.X, self.y.iloc[:2], "length")

    def test_misaligned_indexes(self):
        self.assert_rule(self.X, self.y.iloc[::-1], "alignment")

    def test_duplicate_row_indexes(self):
        X = self.X.copy()
        y = self.y.copy()
        X.index = [0, 0, 1, 2]
        y.index = [0, 0, 1, 2]
        self.assert_rule(X, y, "duplicate")

    def test_duplicate_column_names(self):
        X = pd.concat([self.X, self.X], axis=1)
        self.assert_rule(X, self.y, "duplicate")

    def test_invalid_column_names(self):
        for name in ("", 123):
            with self.subTest(name=name):
                X = self.X.rename(columns={"age": name})
                self.assert_rule(X, self.y, "column_name")

    def test_missing_target(self):
        y = pd.Series([0, 1, np.nan, 1], name="outcome")
        self.assert_rule(self.X, y, "missing_target")

    def test_named_target_in_features(self):
        X = self.X.assign(outcome=self.y)
        self.assert_rule(X, self.y, "target_in_features")

    def test_single_class(self):
        y = pd.Series([1, 1, 1, 1], name="outcome")
        self.assert_rule(self.X, y, "single_class")

    def test_continuous_target(self):
        y = pd.Series([0.1, 0.2, 0.3, 0.4], name="outcome")
        self.assert_rule(self.X, y, "classification_target")

    def test_infinite_target(self):
        for value in (np.inf, -np.inf):
            with self.subTest(value=value):
                y = pd.Series([0, 1, value, 1], name="outcome")
                self.assert_rule(self.X, y, "nonfinite_target")

    def test_mixed_label_types(self):
        y = pd.Series([0, "yes", 1, "no"], dtype=object)
        self.assert_rule(self.X, y, "label_type")


if __name__ == "__main__":
    unittest.main()