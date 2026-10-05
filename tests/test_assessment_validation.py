import unittest
from copy import deepcopy

import pandas as pd

from backend.agents.assessment_validation import validate_dataset_assessment
from backend.agents.data_scientist import assess_classification_dataset


class AssessmentValidationTests(unittest.TestCase):
    def setUp(self):
        self.X = pd.DataFrame({"value": range(10, 90, 10)})
        self.y = pd.Series([0, 1] * 4, name="target")
        self.options = {"validation_fraction": 0.5, "random_seed": 42}
        self.report = assess_classification_dataset(
            self.X, self.y, **self.options
        )

    def test_all_decision_states_validate_without_mutation(self):
        for X in (
            self.X,
            self.X.assign(code=[f"record-{i}" for i in range(8)]),
            self.X.assign(copy=self.y),
        ):
            report = assess_classification_dataset(
                X, self.y, **self.options
            )
            original = deepcopy(report)
            validate_dataset_assessment(report)
            self.assertEqual(report, original)

    def test_contradictory_status_and_technical_flag_are_rejected(self):
        reports = []
        changed = deepcopy(self.report)
        changed["status"] = "blocked"
        reports.append(changed)
        changed = deepcopy(self.report)
        changed["technical_checks_passed"] = False
        reports.append(changed)

        for report in reports:
            with self.assertRaises(ValueError):
                validate_dataset_assessment(report)

    def test_inconsistent_row_counts_are_rejected(self):
        for change in ("target", "split"):
            report = deepcopy(self.report)
            if change == "target":
                report["profile"]["target"]["row_count"] = 999
            else:
                report["split_check"]["training_rows"] = 999
            with self.subTest(change=change):
                with self.assertRaises(ValueError):
                    validate_dataset_assessment(report)

    def test_feature_overlap_and_missing_columns_are_rejected(self):
        for change in ("overlap", "missing", "wrong_type"):
            report = deepcopy(self.report)
            features = report["feature_recommendations"]
            if change == "overlap":
                features["categorical_columns"] = ["value"]
            elif change == "missing":
                features["numeric_columns"] = []
            else:
                features["numeric_columns"] = []
                features["categorical_columns"] = ["value"]
            with self.subTest(change=change):
                with self.assertRaises(ValueError):
                    validate_dataset_assessment(report)

    def test_inconsistent_risk_metadata_is_rejected(self):
        for change in ("count", "review", "certification"):
            report = deepcopy(self.report)
            risks = report["profile"]["risks"]
            if change == "count":
                risks["finding_count"] = 999
            elif change == "review":
                risks["review_required"] = True
            else:
                risks["leakage_assessment"] = "safe"
            with self.subTest(change=change):
                with self.assertRaises(ValueError):
                    validate_dataset_assessment(report)

    def test_target_copy_cannot_be_downgraded_to_review(self):
        report = assess_classification_dataset(
            self.X.assign(copy=self.y), self.y, **self.options
        )
        report["blockers"] = []
        report["status"] = "review_required"
        report["technical_checks_passed"] = True

        with self.assertRaises(ValueError):
            validate_dataset_assessment(report)

    def test_invalid_structure_nonfinite_and_malformed_sections_are_rejected(self):
        reports = []
        report = deepcopy(self.report)
        report["unexpected"] = True
        reports.append(report)
        report = deepcopy(self.report)
        report["split_check"]["validation_fraction"] = float("nan")
        reports.append(report)
        report = deepcopy(self.report)
        report["profile"]["target"] = {}
        reports.append(report)
        report = deepcopy(self.report)
        report["profile"]["risks"]["findings"] = "not-a-list"
        reports.append(report)

        for report in reports:
            with self.assertRaises(ValueError):
                validate_dataset_assessment(report)


if __name__ == "__main__":
    unittest.main()
