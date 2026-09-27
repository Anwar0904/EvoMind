import unittest

import numpy as np
import pandas as pd

from backend.ml.data_validation import validate_feature_columns


class FeatureValidationTests(unittest.TestCase):
    def setUp(self):
        self.X = pd.DataFrame({
            "age": [22, np.nan, 40],
            "city": ["A", "B", np.nan],
        })
        self.options = {
            "numeric_columns": ["age"],
            "categorical_columns": ["city"],
        }

    def assert_rule(self, X, rule, **options):
        errors = validate_feature_columns(X, **options)
        self.assertTrue(
            any(error["rule"] == rule for error in errors),
            errors,
        )

    def test_valid_features_with_missing_cells(self):
        self.assertEqual(
            validate_feature_columns(self.X, **self.options), []
        )

    def test_missing_selected_column(self):
        self.assert_rule(
            self.X,
            "missing_column",
            numeric_columns=["unknown"],
            categorical_columns=["city"],
        )

    def test_duplicate_selection(self):
        self.assert_rule(
            self.X,
            "duplicate_selection",
            numeric_columns=["age"],
            categorical_columns=["age"],
        )

    def test_empty_selection(self):
        self.assert_rule(
            self.X,
            "empty_selection",
            numeric_columns=[],
            categorical_columns=[],
        )

    def test_nonfinite_numeric_values(self):
        for value in (np.inf, -np.inf):
            with self.subTest(value=value):
                X = self.X.copy()
                X.loc[0, "age"] = value
                self.assert_rule(
                    X, "nonfinite_feature", **self.options
                )

    def test_numeric_text_and_booleans_are_rejected(self):
        for values in (["22", "30", "40"], [True, False, True]):
            with self.subTest(values=values):
                X = self.X.copy()
                X["age"] = values
                self.assert_rule(X, "numeric_type", **self.options)

    def test_nontext_categories_are_rejected(self):
        X = self.X.copy()
        X["city"] = [1, 2, 1]
        self.assert_rule(X, "categorical_type", **self.options)

    def test_entirely_missing_columns_are_rejected(self):
        for name in ("age", "city"):
            with self.subTest(column=name):
                X = self.X.copy()
                X[name] = np.nan
                self.assert_rule(X, "empty_feature", **self.options)

    def test_wrong_input_container(self):
        self.assert_rule(
            self.X.to_numpy(), "type", **self.options
        )

    def test_selection_must_be_a_list(self):
        self.assert_rule(
            self.X,
            "type",
            numeric_columns="age",
            categorical_columns=["city"],
        )

    def test_duplicate_dataframe_columns(self):
        X = pd.concat([self.X, self.X[["age"]]], axis=1)
        self.assert_rule(X, "duplicate", **self.options)

    def test_invalid_selected_names(self):
        for name in ("", 123):
            with self.subTest(name=name):
                self.assert_rule(
                    self.X,
                    "column_name",
                    numeric_columns=[name],
                    categorical_columns=["city"],
                )


if __name__ == "__main__":
    unittest.main()