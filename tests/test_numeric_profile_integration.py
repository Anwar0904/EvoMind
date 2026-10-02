import json
import unittest

import pandas as pd

from backend.data.profiling.profile import (
    profile_classification_dataset,
    profile_numeric_dataset,
)


class NumericProfileIntegrationTests(unittest.TestCase):
    def test_invalid_columns_do_not_block_valid_statistics(self):
        X = pd.DataFrame({
            "valid": [1.0, 2.0, 3.0, 4.0],
            "empty": pd.Series([None] * 4, dtype="float64"),
            "infinite": [1.0, float("inf"), 3.0, 4.0],
        })

        report = profile_numeric_dataset(X)
        numeric = report["numeric_distribution"]

        self.assertEqual(
            [item["name"] for item in numeric["columns"]], ["valid"]
        )
        self.assertEqual(
            [item["name"] for item in numeric["skipped_columns"]],
            ["empty", "infinite"],
        )
        self.assertTrue(all(
            item["reason"] for item in numeric["skipped_columns"]
        ))
        json.dumps(report, allow_nan=False)

    def test_text_only_features_have_empty_numeric_summary(self):
        report = profile_numeric_dataset(
            pd.DataFrame({"city": ["Lahore", "Peshawar"]})
        )

        self.assertEqual(report["numeric_distribution"]["columns"], [])
        self.assertEqual(
            report["numeric_distribution"]["skipped_columns"], []
        )
        self.assertEqual(
            report["schema"]["categorical_columns"], ["city"]
        )

    def test_constant_numeric_column_is_described(self):
        report = profile_numeric_dataset(
            pd.DataFrame({"constant": [5, 5, 5]})
        )

        column = report["numeric_distribution"]["columns"][0]
        self.assertEqual(column["mean"], 5.0)
        self.assertEqual(column["outlier_count"], 0)
        self.assertEqual(report["quality"]["constant_columns"], ["constant"])

    def test_classification_report_contains_target_and_outliers(self):
        X = pd.DataFrame({"value": [1, 2, 3, 4, 100, None]})
        y = pd.Series([0, 1, 0, 1, 0, 1], name="target")

        report = profile_classification_dataset(X, y)

        self.assertEqual(report["target"]["row_count"], 6)
        self.assertEqual(
            report["numeric_distribution"]["columns"][0]["outlier_count"],
            1,
        )
        self.assertEqual(
            json.loads(json.dumps(report, allow_nan=False)), report
        )

    def test_overflow_is_recorded_as_skipped(self):
        report = profile_numeric_dataset(
            pd.DataFrame({"extreme": [-1e308, 1e308]})
        )

        self.assertEqual(report["numeric_distribution"]["columns"], [])
        self.assertEqual(
            report["numeric_distribution"]["skipped_columns"][0]["name"],
            "extreme",
        )
        json.dumps(report, allow_nan=False)

    def test_input_and_future_reports_are_independent(self):
        X = pd.DataFrame({"value": [1, 2, 3]})
        original = X.copy(deep=True)

        report = profile_numeric_dataset(X)
        report["numeric_distribution"]["columns"][0]["mean"] = 999

        fresh = profile_numeric_dataset(X)
        self.assertEqual(
            fresh["numeric_distribution"]["columns"][0]["mean"], 2.0
        )
        pd.testing.assert_frame_equal(X, original)


if __name__ == "__main__":
    unittest.main()
