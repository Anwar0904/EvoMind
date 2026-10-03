import json
import unittest
from copy import deepcopy
from unittest.mock import Mock, patch

import pandas as pd

from backend.agents.data_scientist import assess_classification_dataset
from backend.agents.data_scientist_reasoning import (
    build_assessment_evidence,
    reason_about_dataset,
)


class AssessmentEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.X = pd.DataFrame({
            "value": range(10, 90, 10),
            "city": ["private-city-a", "private-city-b"] * 4,
        })
        self.y = pd.Series(
            ["private-class-a", "private-class-b"] * 4,
            name="target",
        )
        self.assessment = assess_classification_dataset(
            self.X, self.y, validation_fraction=0.5
        )

    def test_counts_are_preserved_without_category_values_or_class_labels(self):
        evidence = build_assessment_evidence(self.assessment)
        encoded = json.dumps(evidence, allow_nan=False)

        self.assertEqual(evidence["dataset"]["row_count"], 8)
        self.assertEqual(evidence["target"]["class_count"], 2)
        self.assertEqual(
            evidence["column/1"]["categorical_statistics"]
            ["unique_observed_count"], 2
        )
        for value in (
            "private-city-a", "private-city-b",
            "private-class-a", "private-class-b",
        ):
            self.assertNotIn(value, encoded)

    def test_column_coverage_is_bounded_and_explicit(self):
        X = pd.DataFrame({
            f"feature-{i}": [10 * row + i for row in range(8)]
            for i in range(25)
        })
        assessment = assess_classification_dataset(
            X, self.y, validation_fraction=0.5
        )
        evidence = build_assessment_evidence(assessment)

        self.assertEqual(evidence["coverage"]["profile_column_count"], 25)
        self.assertEqual(evidence["coverage"]["included_column_count"], 20)
        self.assertIn("column/19", evidence)
        self.assertNotIn("column/20", evidence)

    def test_risk_coverage_is_bounded_without_changing_status(self):
        X = pd.DataFrame({
            f"code-{i}": [f"column-{i}-row-{row}" for row in range(8)]
            for i in range(24)
        })
        assessment = assess_classification_dataset(
            X, self.y, validation_fraction=0.5
        )
        evidence = build_assessment_evidence(assessment)

        self.assertEqual(evidence["assessment"]["status"], "review_required")
        self.assertEqual(evidence["coverage"]["risk_finding_count"], 24)
        self.assertEqual(evidence["coverage"]["included_risk_count"], 20)
        self.assertIn("risk/19", evidence)
        self.assertNotIn("risk/20", evidence)

    def test_size_limit_prevents_client_call(self):
        client = Mock()

        with patch(
            "backend.agents.data_scientist_reasoning.MAX_EVIDENCE_CHARACTERS",
            10,
        ):
            with self.assertRaisesRegex(ValueError, "size limit"):
                reason_about_dataset(client, self.assessment)

        client.generate.assert_not_called()

    def test_invalid_assessment_prevents_client_call(self):
        assessment = deepcopy(self.assessment)
        assessment["technical_checks_passed"] = False
        client = Mock()

        with self.assertRaises(ValueError):
            reason_about_dataset(client, assessment)

        client.generate.assert_not_called()

    def test_evidence_does_not_share_mutable_assessment_values(self):
        original = deepcopy(self.assessment)
        evidence = build_assessment_evidence(self.assessment)
        evidence["split"]["training_rows"] = 999
        evidence["column/0"]["missing"]["count"] = 999

        self.assertEqual(self.assessment, original)


if __name__ == "__main__":
    unittest.main()
