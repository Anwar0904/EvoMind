import json
import unittest
from unittest.mock import patch

import pandas as pd

from backend.data.profiling.profile import profile_classification_dataset


class ClassificationProfileTests(unittest.TestCase):
    def setUp(self):
        self.X = pd.DataFrame({
            "age": [20, 30, None, 40],
            "city": ["Lahore", "Lahore", "Peshawar", "Islamabad"],
        })
        self.y = pd.Series(
            ["normal", "normal", "normal", "fraud"],
            name="target",
        )

    def test_combines_feature_quality_and_target_distribution(self):
        report = profile_classification_dataset(self.X, self.y)

        self.assertEqual(report["row_count"], 4)
        self.assertEqual(report["target"]["row_count"], 4)
        self.assertEqual(report["column_count"], 2)
        self.assertEqual(
            report["quality"]["missing_values"]["age"]["count"], 1
        )
        self.assertEqual(
            report["target"]["largest_to_smallest_ratio"], 3.0
        )
        self.assertNotIn("target", [
            column["name"] for column in report["columns"]
        ])

    def test_invalid_target_stops_before_feature_profiling(self):
        invalid = self.y.copy()
        invalid.iloc[0] = None

        with patch(
            "backend.data.profiling.profile.profile_dataset"
        ) as profile:
            with self.assertRaises(ValueError):
                profile_classification_dataset(self.X, invalid)

        profile.assert_not_called()

    def test_target_column_in_features_is_rejected(self):
        with self.assertRaises(ValueError):
            profile_classification_dataset(
                self.X.assign(target=self.y), self.y
            )

    def test_report_survives_json_round_trip(self):
        report = profile_classification_dataset(self.X, self.y)

        self.assertEqual(
            json.loads(json.dumps(report, allow_nan=False)),
            report,
        )

    def test_inputs_and_future_reports_are_independent(self):
        original_X = self.X.copy(deep=True)
        original_y = self.y.copy(deep=True)

        report = profile_classification_dataset(self.X, self.y)
        report["schema"]["numeric_columns"].clear()
        report["target"]["classes"][0]["count"] = 999

        fresh = profile_classification_dataset(self.X, self.y)

        self.assertEqual(fresh["schema"]["numeric_columns"], ["age"])
        self.assertEqual(fresh["target"]["classes"][0]["count"], 3)
        pd.testing.assert_frame_equal(self.X, original_X)
        pd.testing.assert_series_equal(self.y, original_y)


if __name__ == "__main__":
    unittest.main()
