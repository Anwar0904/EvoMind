import unittest
from unittest.mock import patch

import pandas as pd

from backend.data.profiling.profile import profile_classification_dataset


class RiskProfileIntegrationTests(unittest.TestCase):
    def test_risk_evidence_is_included_with_statistics(self):
        X = pd.DataFrame({
            "copy": [0, 1, 0, 1],
            "code": ["a", "b", "c", "d"],
        })
        y = pd.Series([0, 1, 0, 1], name="target")

        report = profile_classification_dataset(X, y)
        risks = report["risks"]
        rules = {item["rule"] for item in risks["findings"]}

        self.assertIn("exact_target_copy", rules)
        self.assertIn("unique_text_values", rules)
        self.assertEqual(risks["finding_count"], len(risks["findings"]))
        self.assertIn("numeric_distribution", report)
        self.assertIn("categorical_distribution", report)
        self.assertEqual(report["target"]["row_count"], report["row_count"])

    def test_no_findings_does_not_certify_safety(self):
        X = pd.DataFrame({"value": [10, 20, 30, 40]})
        y = pd.Series([0, 1, 0, 1], name="target")

        risks = profile_classification_dataset(X, y)["risks"]

        self.assertEqual(risks["findings"], [])
        self.assertEqual(risks["leakage_assessment"], "not_certified")

    def test_invalid_target_stops_before_risk_analysis(self):
        X = pd.DataFrame({"value": [10, 20, 30, 40]})
        y = pd.Series([0, 1, None, 1], name="target")

        with patch(
            "backend.data.quality.risks.analyze_classification_risks"
        ) as analyze:
            with self.assertRaises(ValueError):
                profile_classification_dataset(X, y)

        analyze.assert_not_called()

    def test_returned_findings_do_not_affect_future_reports(self):
        X = pd.DataFrame({"copy": [0, 1, 0, 1]})
        y = pd.Series([0, 1, 0, 1], name="target")

        report = profile_classification_dataset(X, y)
        report["risks"]["findings"][0]["evidence"]["matching_rows"] = 999

        fresh = profile_classification_dataset(X, y)

        self.assertEqual(
            fresh["risks"]["findings"][0]["evidence"]["matching_rows"], 4
        )


if __name__ == "__main__":
    unittest.main()
