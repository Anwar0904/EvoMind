import json
import unittest

import pandas as pd

from backend.agents.data_scientist import assess_classification_dataset
from backend.evaluation.splitting import split_classification_data


class DataScientistAssessmentTests(unittest.TestCase):
    def setUp(self):
        self.X = pd.DataFrame({
            "value": [10, 20, 30, 40, 50, 60, 70, 80],
        })
        self.y = pd.Series([0, 1, 0, 1, 0, 1, 0, 1], name="target")
        self.options = {"validation_fraction": 0.5, "random_seed": 42}

    def assess(self, X=None, y=None):
        return assess_classification_dataset(
            self.X if X is None else X,
            self.y if y is None else y,
            **self.options,
        )

    def test_valid_dataset_is_technically_eligible(self):
        report = self.assess()

        self.assertEqual(report["status"], "eligible_for_search")
        self.assertTrue(report["technical_checks_passed"])
        self.assertEqual(report["blockers"], [])
        self.assertEqual(report["split_check"]["training_rows"], 4)
        self.assertEqual(report["split_check"]["validation_rows"], 4)
        self.assertEqual(report["leakage_assessment"], "not_certified")

    def test_exact_target_copy_blocks_search(self):
        report = self.assess(X=self.X.assign(copy=self.y))

        self.assertEqual(report["status"], "blocked")
        self.assertFalse(report["technical_checks_passed"])
        self.assertIn(
            "exact_target_copy",
            [item["rule"] for item in report["blockers"]],
        )

    def test_unique_text_values_require_review(self):
        report = self.assess(
            X=self.X.assign(code=[f"record-{i}" for i in range(8)])
        )

        self.assertEqual(report["status"], "review_required")
        self.assertTrue(report["technical_checks_passed"])
        self.assertEqual(report["blockers"], [])

    def test_rare_class_blocks_holdout(self):
        y = pd.Series([0, 0, 0, 0, 0, 0, 0, 1], name="target")
        report = self.assess(y=y)

        self.assertEqual(report["status"], "blocked")
        self.assertFalse(report["split_check"]["feasible"])
        self.assertIn(
            "holdout_split_failed",
            [item["rule"] for item in report["blockers"]],
        )

    def test_no_supported_features_blocks_search(self):
        report = self.assess(
            X=pd.DataFrame({"constant": [1] * 8})
        )

        self.assertEqual(report["status"], "blocked")
        self.assertIn(
            "no_valid_feature_selection",
            [item["rule"] for item in report["blockers"]],
        )

    def test_training_partition_with_all_missing_feature_is_blocked(self):
        partition = split_classification_data(
            self.X, self.y, **self.options
        )
        X = pd.DataFrame(
            {"sparse": float("nan")}, index=self.X.index
        )
        for value, index in enumerate(partition.X_validation.index, 1):
            X.loc[index, "sparse"] = value

        report = self.assess(X=X)

        self.assertEqual(
            report["feature_recommendations"]["numeric_columns"], ["sparse"]
        )
        self.assertTrue(report["split_check"]["feasible"])
        self.assertEqual(report["status"], "blocked")
        self.assertIn(
            "training_features_invalid",
            [item["rule"] for item in report["blockers"]],
        )
        self.assertTrue(report["split_check"]["training_feature_errors"])

    def test_invalid_target_is_rejected(self):
        y = self.y.astype("float64")
        y.iloc[0] = None

        with self.assertRaises(ValueError):
            self.assess(y=y)

    def test_reports_are_json_compatible_and_inputs_remain_unchanged(self):
        original_X = self.X.copy(deep=True)
        original_y = self.y.copy(deep=True)

        report = self.assess()
        self.assertEqual(
            json.loads(json.dumps(report, allow_nan=False)), report
        )
        report["feature_recommendations"]["numeric_columns"].clear()

        self.assertEqual(
            self.assess()["feature_recommendations"]["numeric_columns"],
            ["value"],
        )
        pd.testing.assert_frame_equal(self.X, original_X)
        pd.testing.assert_series_equal(self.y, original_y)


if __name__ == "__main__":
    unittest.main()
