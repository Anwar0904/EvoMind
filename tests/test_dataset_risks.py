import json
import unittest
from unittest.mock import patch

import pandas as pd

from backend.data.quality.risks import analyze_classification_risks


class DatasetRiskTests(unittest.TestCase):
    def test_exact_target_copy_is_reported(self):
        X = pd.DataFrame({"copy": [0, 1, 0, 1]})
        y = pd.Series([0, 1, 0, 1], name="target")

        report = analyze_classification_risks(X, y)
        finding = next(
            item for item in report["findings"]
            if item["rule"] == "exact_target_copy"
        )

        self.assertEqual(finding["columns"], ["copy"])
        self.assertEqual(finding["evidence"]["matching_rows"], 4)

    def test_partial_match_is_not_an_exact_copy(self):
        X = pd.DataFrame({"partial": [0, 1, None, 1]})
        y = pd.Series([0, 1, 0, 1], name="target")

        report = analyze_classification_risks(X, y)

        self.assertNotIn(
            "exact_target_copy",
            [item["rule"] for item in report["findings"]],
        )

    def test_unique_text_values_use_observed_counts(self):
        X = pd.DataFrame({"code": ["a", "b", None, "c"]})
        y = pd.Series([0, 1, 0, 1], name="target")

        report = analyze_classification_risks(X, y)
        finding = next(
            item for item in report["findings"]
            if item["rule"] == "unique_text_values"
        )

        self.assertEqual(finding["evidence"], {
            "observed_count": 3,
            "unique_observed_count": 3,
        })

    def test_repeated_feature_rows_are_reported_even_with_different_targets(self):
        X = pd.DataFrame({"value": [10, 10, 20, 30]})
        y = pd.Series([0, 1, 0, 1], name="target")

        report = analyze_classification_risks(X, y)
        finding = next(
            item for item in report["findings"]
            if item["rule"] == "repeated_feature_rows"
        )

        self.assertEqual(finding["evidence"]["extra_duplicate_rows"], 1)

    def test_rare_class_and_datetime_split_concerns(self):
        X = pd.DataFrame({
            "value": [10, 20, 30, 40],
            "date": pd.date_range("2026-01-01", periods=4),
        })
        y = pd.Series([0, 0, 0, 1], name="target")

        report = analyze_classification_risks(X, y)
        findings = {item["rule"]: item for item in report["findings"]}

        self.assertEqual(
            findings["insufficient_class_rows"]["evidence"],
            {"smallest_class_count": 1},
        )
        self.assertEqual(
            findings["datetime_split_review"]["columns"], ["date"]
        )

    def test_no_findings_does_not_certify_leakage_safety(self):
        X = pd.DataFrame({"value": [10, 20, 30, 40]})
        y = pd.Series([0, 1, 0, 1], name="target")

        report = analyze_classification_risks(X, y)

        self.assertEqual(report["findings"], [])
        self.assertFalse(report["review_required"])
        self.assertEqual(report["leakage_assessment"], "not_certified")

    def test_invalid_target_stops_before_quality_analysis(self):
        X = pd.DataFrame({"value": [10, 20, 30, 40]})
        y = pd.Series([0, 1, None, 1], name="target")

        with patch("backend.data.quality.risks.analyze_quality") as quality:
            with self.assertRaises(ValueError):
                analyze_classification_risks(X, y)

        quality.assert_not_called()

    def test_report_is_json_compatible_and_inputs_are_unchanged(self):
        X = pd.DataFrame({"copy": [0, 1, 0, 1]})
        y = pd.Series([0, 1, 0, 1], name="target")
        original_X = X.copy(deep=True)
        original_y = y.copy(deep=True)

        report = analyze_classification_risks(X, y)

        self.assertEqual(
            json.loads(json.dumps(report, allow_nan=False)), report
        )
        pd.testing.assert_frame_equal(X, original_X)
        pd.testing.assert_series_equal(y, original_y)


if __name__ == "__main__":
    unittest.main()
