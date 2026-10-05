import json
import unittest

import pandas as pd

from backend.data.schema.recommendations import recommend_classification_features


class FeatureRecommendationTests(unittest.TestCase):
    def test_supported_features_are_selected_in_column_order(self):
        X = pd.DataFrame({
            "number": pd.Series([1, 2, None], dtype=object),
            "city": ["a", "b", "a"],
            "second_number": [10.0, 20.0, 30.0],
        })

        report = recommend_classification_features(X)

        self.assertEqual(
            report["numeric_columns"], ["number", "second_number"]
        )
        self.assertEqual(report["categorical_columns"], ["city"])
        self.assertEqual(report["excluded_columns"], [])
        self.assertTrue(report["ready_for_feature_validation"])

    def test_exclusions_include_reasons_and_validation_errors(self):
        X = pd.DataFrame({
            "usable": [1, 2, 3],
            "constant": ["same"] * 3,
            "empty": [None] * 3,
            "flag": [True, False, True],
            "date": pd.to_datetime([
                "2026-01-01", "2026-01-02", "2026-01-03"
            ]),
            "mixed": [1, "two", 3],
            "infinite": [1.0, float("inf"), 3.0],
        })

        report = recommend_classification_features(X)
        excluded = {
            item["name"]: item for item in report["excluded_columns"]
        }

        self.assertEqual(report["numeric_columns"], ["usable"])
        self.assertEqual(
            excluded["constant"]["reason"], "constant_observed_values"
        )
        self.assertEqual(
            excluded["flag"]["reason"], "boolean_conversion_required"
        )
        self.assertEqual(
            excluded["date"]["reason"],
            "datetime_feature_engineering_required",
        )
        self.assertEqual(
            excluded["mixed"]["reason"], "unsupported_values"
        )
        self.assertEqual(excluded["empty"]["errors"][0]["rule"], "empty_feature")
        self.assertEqual(
            excluded["infinite"]["errors"][0]["rule"], "nonfinite_feature"
        )

    def test_no_usable_features_is_reported_without_claiming_readiness(self):
        report = recommend_classification_features(
            pd.DataFrame({"constant": [1, 1], "empty": [None, None]})
        )

        self.assertEqual(report["numeric_columns"], [])
        self.assertEqual(report["categorical_columns"], [])
        self.assertFalse(report["ready_for_feature_validation"])
        self.assertTrue(report["validation_errors"])

    def test_nested_values_are_excluded(self):
        report = recommend_classification_features(pd.DataFrame({
            "usable": [1, 2],
            "nested": [[1], [2]],
        }))

        self.assertEqual(report["numeric_columns"], ["usable"])
        self.assertEqual(
            report["excluded_columns"][0]["reason"], "unsupported_values"
        )

    def test_inputs_and_future_reports_are_independent(self):
        X = pd.DataFrame({"number": [1, 2], "city": ["a", "b"]})
        original = X.copy(deep=True)

        report = recommend_classification_features(X)
        report["numeric_columns"].clear()

        fresh = recommend_classification_features(X)

        self.assertEqual(fresh["numeric_columns"], ["number"])
        pd.testing.assert_frame_equal(X, original)

    def test_report_is_json_compatible(self):
        report = recommend_classification_features(
            pd.DataFrame({"number": [1, 2], "empty": [None, None]})
        )

        self.assertEqual(
            json.loads(json.dumps(report, allow_nan=False)), report
        )

    def test_invalid_inputs_are_rejected(self):
        with self.assertRaises(TypeError):
            recommend_classification_features([1, 2])
        with self.assertRaises(ValueError):
            recommend_classification_features(pd.DataFrame())


if __name__ == "__main__":
    unittest.main()
