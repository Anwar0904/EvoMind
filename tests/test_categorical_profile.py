import json
import unittest

import pandas as pd

from backend.data.profiling.categorical import analyze_categorical_distributions


class CategoricalProfileTests(unittest.TestCase):
    def test_frequencies_cardinality_and_remaining_counts(self):
        X = pd.DataFrame({
            "city": ["Lahore", "Lahore", "Peshawar", "Islamabad", None],
        })

        column = analyze_categorical_distributions(
            X, categorical_columns=["city"], top_k=2
        )["columns"][0]

        self.assertEqual(column["observed_count"], 4)
        self.assertEqual(column["missing_count"], 1)
        self.assertEqual(column["unique_observed_count"], 3)
        self.assertEqual(column["unique_to_observed_ratio"], 0.75)
        self.assertEqual(column["top_categories"][0], {
            "value": "Lahore", "count": 2, "percentage": 50.0,
        })
        self.assertEqual(column["remaining_category_count"], 1)
        self.assertEqual(column["remaining_observed_count"], 1)

    def test_frequency_ties_are_sorted_by_text(self):
        X = pd.DataFrame({"text": ["z", "a", "z", "a", "m"]})
        reordered = X.iloc[::-1].copy()

        first = analyze_categorical_distributions(
            X, categorical_columns=["text"]
        )
        second = analyze_categorical_distributions(
            reordered, categorical_columns=["text"]
        )

        self.assertEqual(first, second)
        self.assertEqual(
            [item["value"] for item in first["columns"][0]["top_categories"]],
            ["a", "z", "m"],
        )

    def test_unused_categorical_levels_are_excluded(self):
        X = pd.DataFrame({
            "text": pd.Categorical(
                ["a", "b", "a"], categories=["a", "b", "unused"]
            ),
        })

        column = analyze_categorical_distributions(
            X, categorical_columns=["text"], top_k=10
        )["columns"][0]

        self.assertEqual(column["unique_observed_count"], 2)
        self.assertEqual(column["remaining_category_count"], 0)
        self.assertEqual(column["remaining_observed_count"], 0)
        self.assertAlmostEqual(
            sum(item["percentage"] for item in column["top_categories"]),
            100.0,
        )

    def test_missing_values_and_column_order(self):
        X = pd.DataFrame({
            "first": pd.Series(["a", pd.NA, "b"], dtype="string"),
            "second": ["x", "x", "y"],
        })

        report = analyze_categorical_distributions(
            X, categorical_columns=["second", "first"]
        )

        self.assertEqual(
            [item["name"] for item in report["columns"]],
            ["second", "first"],
        )
        self.assertEqual(report["columns"][1]["missing_count"], 1)

    def test_invalid_top_k_is_rejected(self):
        X = pd.DataFrame({"text": ["a", "b"]})

        for top_k in (True, 0, -1, 1.5, "2", None):
            with self.subTest(top_k=top_k):
                with self.assertRaises(ValueError):
                    analyze_categorical_distributions(
                        X, categorical_columns=["text"], top_k=top_k
                    )

    def test_invalid_features_are_rejected(self):
        for values in ([None, None], [1, 2], ["a", 2], [True, False]):
            with self.subTest(values=values):
                with self.assertRaises(ValueError):
                    analyze_categorical_distributions(
                        pd.DataFrame({"text": values}),
                        categorical_columns=["text"],
                    )

    def test_inputs_and_future_reports_are_independent(self):
        X = pd.DataFrame({"text": ["a", "b", "a"]})
        original = X.copy(deep=True)

        report = analyze_categorical_distributions(
            X, categorical_columns=["text"]
        )
        report["columns"][0]["top_categories"][0]["count"] = 999

        fresh = analyze_categorical_distributions(
            X, categorical_columns=["text"]
        )

        self.assertEqual(
            fresh["columns"][0]["top_categories"][0]["count"], 2
        )
        pd.testing.assert_frame_equal(X, original)

    def test_report_survives_json_round_trip(self):
        report = analyze_categorical_distributions(
            pd.DataFrame({"text": ["a", "b", None]}),
            categorical_columns=["text"],
        )

        self.assertEqual(
            json.loads(json.dumps(report, allow_nan=False)), report
        )


if __name__ == "__main__":
    unittest.main()
