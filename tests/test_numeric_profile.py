import json
import unittest

import pandas as pd

from backend.data.profiling.numeric import analyze_numeric_distributions


class NumericProfileTests(unittest.TestCase):
    def test_statistics_and_outlier_percentage(self):
        X = pd.DataFrame({"value": [1, 2, 3, 4, 100, None]})

        report = analyze_numeric_distributions(
            X, numeric_columns=["value"]
        )
        column = report["columns"][0]

        self.assertEqual(column["observed_count"], 5)
        self.assertEqual(column["missing_count"], 1)
        self.assertEqual(column["mean"], 22.0)
        self.assertEqual(column["median"], 3.0)
        self.assertEqual(column["q1"], 2.0)
        self.assertEqual(column["q3"], 4.0)
        self.assertEqual(column["lower_outlier_bound"], -1.0)
        self.assertEqual(column["upper_outlier_bound"], 7.0)
        self.assertEqual(column["outlier_count"], 1)
        self.assertEqual(column["outlier_percentage"], 20.0)
        self.assertAlmostEqual(
            column["standard_deviation"], 39.01281840626232
        )

    def test_constant_and_single_observed_value(self):
        for values in ([5, 5, 5], [5, None, None]):
            with self.subTest(values=values):
                report = analyze_numeric_distributions(
                    pd.DataFrame({"value": values}),
                    numeric_columns=["value"],
                )
                column = report["columns"][0]
                self.assertEqual(column["iqr"], 0.0)
                self.assertEqual(column["standard_deviation"], 0.0)
                self.assertEqual(column["outlier_count"], 0)

    def test_values_on_bounds_are_not_outliers(self):
        X = pd.DataFrame({"value": [-3, 0, 1, 2, 5]})

        column = analyze_numeric_distributions(
            X, numeric_columns=["value"]
        )["columns"][0]

        self.assertEqual(column["lower_outlier_bound"], -3.0)
        self.assertEqual(column["upper_outlier_bound"], 5.0)
        self.assertEqual(column["outlier_count"], 0)

    def test_nullable_numbers_and_selected_column_order(self):
        X = pd.DataFrame({
            "first": pd.Series([1, pd.NA, 3], dtype="Int64"),
            "second": [10.0, 20.0, 30.0],
            "text": ["a", "b", "c"],
        })

        report = analyze_numeric_distributions(
            X, numeric_columns=["second", "first"]
        )

        self.assertEqual(
            [column["name"] for column in report["columns"]],
            ["second", "first"],
        )
        self.assertEqual(report["columns"][1]["missing_count"], 1)

    def test_invalid_numeric_features_are_rejected(self):
        frames = [
            pd.DataFrame({"value": [None, None]}),
            pd.DataFrame({"value": [1.0, float("inf")]}),
            pd.DataFrame({"value": ["1", "2"]}),
            pd.DataFrame({"value": [True, False]}),
        ]

        for X in frames:
            with self.subTest(dtype=str(X["value"].dtype)):
                with self.assertRaises(ValueError):
                    analyze_numeric_distributions(
                        X, numeric_columns=["value"]
                    )

        with self.assertRaises(ValueError):
            analyze_numeric_distributions(
                pd.DataFrame({"value": [1, 2]}),
                numeric_columns=[],
            )

    def test_overflowing_statistics_are_rejected(self):
        with self.assertRaises(ValueError):
            analyze_numeric_distributions(
                pd.DataFrame({"value": [-1e308, 1e308]}),
                numeric_columns=["value"],
            )

    def test_inputs_and_future_reports_are_independent(self):
        X = pd.DataFrame({"value": [1, 2, None, 4]})
        original = X.copy(deep=True)

        report = analyze_numeric_distributions(
            X, numeric_columns=["value"]
        )
        report["columns"][0]["mean"] = 999

        fresh = analyze_numeric_distributions(
            X, numeric_columns=["value"]
        )

        self.assertNotEqual(fresh["columns"][0]["mean"], 999)
        pd.testing.assert_frame_equal(X, original)

    def test_report_survives_json_round_trip(self):
        report = analyze_numeric_distributions(
            pd.DataFrame({"value": [1, 2, 3]}),
            numeric_columns=["value"],
        )

        self.assertEqual(
            json.loads(json.dumps(report, allow_nan=False)), report
        )


if __name__ == "__main__":
    unittest.main()
