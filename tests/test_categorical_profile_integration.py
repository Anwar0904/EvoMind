import json
import unittest

import pandas as pd

from backend.data.profiling.profile import (
    profile_classification_dataset,
    profile_feature_distributions,
)


class CategoricalProfileIntegrationTests(unittest.TestCase):
    def test_combines_numeric_and_categorical_statistics(self):
        X = pd.DataFrame({
            "number": [1, 2, 3, 4, 100],
            "city": ["a", "b", "a", "b", "a"],
        })

        report = profile_feature_distributions(X)

        self.assertEqual(
            report["numeric_distribution"]["columns"][0]["outlier_count"],
            1,
        )
        categorical = report["categorical_distribution"]["columns"][0]
        self.assertEqual(categorical["unique_observed_count"], 2)
        self.assertEqual(categorical["top_categories"][0]["percentage"], 60.0)

    def test_all_missing_text_is_skipped_without_blocking_valid_column(self):
        X = pd.DataFrame({
            "city": ["a", "b", "a"],
            "empty": pd.Series([None] * 3, dtype="string"),
        })

        report = profile_feature_distributions(X)
        categorical = report["categorical_distribution"]

        self.assertEqual(
            [item["name"] for item in categorical["columns"]], ["city"]
        )
        self.assertEqual(categorical["skipped_columns"][0]["name"], "empty")
        self.assertTrue(categorical["skipped_columns"][0]["reason"])

    def test_numeric_only_data_has_empty_categorical_summary(self):
        report = profile_feature_distributions(
            pd.DataFrame({"number": [1, 2, 3]})
        )

        self.assertEqual(report["categorical_distribution"]["columns"], [])
        self.assertEqual(
            report["categorical_distribution"]["skipped_columns"], []
        )

    def test_top_k_limits_display_without_losing_total_cardinality(self):
        report = profile_feature_distributions(
            pd.DataFrame({"city": ["a", "b", "c", "d"]}),
            top_k=2,
        )
        column = report["categorical_distribution"]["columns"][0]

        self.assertEqual(len(column["top_categories"]), 2)
        self.assertEqual(column["unique_observed_count"], 4)
        self.assertEqual(column["remaining_category_count"], 2)
        self.assertEqual(column["remaining_observed_count"], 2)

    def test_invalid_top_k_is_rejected_for_numeric_only_data(self):
        X = pd.DataFrame({"number": [1, 2]})

        for top_k in (True, 0, -1, 1.5):
            with self.subTest(top_k=top_k):
                with self.assertRaises(ValueError):
                    profile_feature_distributions(X, top_k=top_k)

    def test_classification_report_is_json_compatible_and_preserves_inputs(self):
        X = pd.DataFrame({"number": [1, 2, 3, 4], "city": ["a", "b", "a", "b"]})
        y = pd.Series([0, 1, 0, 1], name="target")
        original_X = X.copy(deep=True)
        original_y = y.copy(deep=True)

        report = profile_classification_dataset(X, y)

        self.assertIn("numeric_distribution", report)
        self.assertIn("categorical_distribution", report)
        self.assertEqual(report["target"]["row_count"], 4)
        self.assertEqual(
            json.loads(json.dumps(report, allow_nan=False)), report
        )
        pd.testing.assert_frame_equal(X, original_X)
        pd.testing.assert_series_equal(y, original_y)


if __name__ == "__main__":
    unittest.main()
