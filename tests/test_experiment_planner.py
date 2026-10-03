import json
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from backend.agents.data_scientist import assess_classification_dataset
from backend.agents.experiment_planner import (
    AssessmentPlanningBlocked,
    plan_research_comparisons,
    validate_comparison_plan,
)
from backend.ml.validation import validate_pipeline


ROOT = Path(__file__).resolve().parents[1]


class ExperimentPlannerTests(unittest.TestCase):
    def setUp(self):
        self.X = pd.DataFrame({"value": [1, 3, 2, 4, 5, 7, 6, 8]})
        self.y = pd.Series([0, 1] * 4, name="target")
        self.assessment = assess_classification_dataset(
            self.X, self.y, validation_fraction=0.5, random_seed=17
        )
        self.reference = json.loads(
            (ROOT / "contracts/examples/pipeline.v1.json").read_text(
                encoding="utf-8"
            )
        )
        schema = json.loads(
            (ROOT / "contracts/research-hypotheses.v1.schema.json").read_text(
                encoding="utf-8"
            )
        )
        rules = schema["properties"]["hypotheses"]["items"]["allOf"]
        self.statements = {
            rule["if"]["properties"]["comparison"]["const"]:
            rule["then"]["properties"]["statement"]["const"]
            for rule in rules
        }
        self.research = {
            "schema_version": "1.0",
            "agent": "research",
            "assessment_status": self.assessment["status"],
            "objective": "Improve validation macro F1",
            "hypotheses": [
                self.hypothesis(1, "standard_scaling_vs_no_scaling"),
                self.hypothesis(2, "class_weight_none_vs_balanced"),
                self.hypothesis(3, "logistic_regression_vs_random_forest"),
            ],
            "limitations": ["These comparisons have not been executed."],
        }

    def hypothesis(self, number, comparison):
        return {
            "hypothesis_id": f"H{number}",
            "comparison": comparison,
            "statement": self.statements[comparison],
            "evidence_ids": (
                ["target"] if comparison == "class_weight_none_vs_balanced"
                else ["column/0"]
            ),
            "rationale": "Measure the comparison under a fixed protocol.",
        }

    def plan(self, **options):
        return plan_research_comparisons(
            self.research, self.assessment, self.reference, **options
        )

    def validate(self, plan):
        validate_comparison_plan(
            plan, self.research, self.assessment, self.reference
        )

    def test_complete_plan_has_valid_pipelines_and_exact_settings(self):
        plan = self.plan()
        self.validate(plan)
        self.assertEqual(plan["planned_evaluations"], 6)
        self.assertEqual(plan["primary_metric"], "f1_macro")
        self.assertEqual(plan["settings"], {
            "numeric_columns": ["value"],
            "categorical_columns": [],
            "validation_fraction": 0.5,
            "random_seed": 17,
        })
        for comparison in plan["comparisons"]:
            self.assertEqual(validate_pipeline(comparison["baseline"]), [])
            self.assertEqual(validate_pipeline(comparison["candidate"]), [])

    def test_scaling_changes_only_the_scaler(self):
        comparison = self.plan()["comparisons"][0]
        expected_baseline = deepcopy(self.reference)
        expected_baseline["preprocessing"]["numeric"]["scaler"] = "none"
        expected_candidate = deepcopy(expected_baseline)
        expected_candidate["preprocessing"]["numeric"]["scaler"] = "standard"
        self.assertEqual(comparison["baseline"], expected_baseline)
        self.assertEqual(comparison["candidate"], expected_candidate)

    def test_class_weight_changes_only_class_weight(self):
        comparison = self.plan()["comparisons"][1]
        expected_baseline = deepcopy(self.reference)
        expected_baseline["model"]["hyperparameters"]["class_weight"] = None
        expected_candidate = deepcopy(expected_baseline)
        expected_candidate["model"]["hyperparameters"]["class_weight"] = "balanced"
        self.assertEqual(comparison["baseline"], expected_baseline)
        self.assertEqual(comparison["candidate"], expected_candidate)

    def test_model_replacement_preserves_preprocessing_and_weight(self):
        reference = deepcopy(self.reference)
        reference["model"]["hyperparameters"]["class_weight"] = "balanced"
        plan = plan_research_comparisons(
            self.research, self.assessment, reference
        )
        comparison = plan["comparisons"][2]
        self.assertEqual(comparison["baseline"], reference)
        self.assertEqual(
            comparison["candidate"]["preprocessing"],
            reference["preprocessing"],
        )
        self.assertEqual(comparison["candidate"]["model"], {
            "name": "random_forest",
            "hyperparameters": {
                "n_estimators": 100,
                "max_depth": None,
                "min_samples_leaf": 1,
                "max_features": "sqrt",
                "class_weight": "balanced",
                "random_state": 17,
            },
        })

    def test_budget_rejects_whole_plan_without_truncation(self):
        original = deepcopy(self.research)
        with self.assertRaisesRegex(ValueError, "exceeds"):
            self.plan(max_evaluations=4)
        self.assertEqual(self.research, original)

    def test_one_comparison_fits_two_evaluation_budget(self):
        research = deepcopy(self.research)
        research["hypotheses"] = research["hypotheses"][:1]
        plan = plan_research_comparisons(
            research, self.assessment, self.reference,
            max_evaluations=2, timeout_seconds=12,
        )
        self.assertEqual(plan["planned_evaluations"], 2)
        self.assertEqual(plan["timeout_seconds"], 12)
        validate_comparison_plan(
            plan, research, self.assessment, self.reference
        )

    def test_invalid_resource_settings_are_rejected(self):
        for budget in [True, 1, 7, 2.0, "6"]:
            with self.subTest(budget=budget):
                with self.assertRaises(ValueError):
                    self.plan(max_evaluations=budget)
        for timeout in [True, 0, -1, float("nan"), float("inf"), "30"]:
            with self.subTest(timeout=timeout):
                with self.assertRaises(ValueError):
                    self.plan(timeout_seconds=timeout)

    def test_blocked_and_review_assessments_cannot_be_planned(self):
        blocked = self.X.assign(copied_target=self.y)
        review = self.X.assign(record_code=[f"record-{i}" for i in range(8)])
        for X, expected in [(blocked, "blocked"), (review, "review_required")]:
            assessment = assess_classification_dataset(
                X, self.y, validation_fraction=0.5, random_seed=17
            )
            self.assertEqual(assessment["status"], expected)
            research = deepcopy(self.research)
            research["assessment_status"] = expected
            with self.assertRaises(AssessmentPlanningBlocked) as caught:
                plan_research_comparisons(research, assessment, self.reference)
            self.assertEqual(caught.exception.assessment, assessment)

    def test_invalid_research_and_reference_are_rejected(self):
        research = deepcopy(self.research)
        research["hypotheses"][0]["evidence_ids"] = ["unknown"]
        with self.assertRaises(ValueError):
            plan_research_comparisons(
                research, self.assessment, self.reference
            )

        reference = deepcopy(self.reference)
        reference["model"]["hyperparameters"]["C"] = -1
        with self.assertRaises(ValueError):
            plan_research_comparisons(
                self.research, self.assessment, reference
            )

    def test_random_forest_reference_is_supported(self):
        self.reference["model"] = {
            "name": "random_forest",
            "hyperparameters": {
                "n_estimators": 100,
                "max_depth": None,
                "min_samples_leaf": 1,
                "max_features": "sqrt",
                "class_weight": None,
                "random_state": 17,
            },
        }
        plan = self.plan()
        family = next(
            pair for pair in plan["comparisons"]
            if pair["comparison"] == "logistic_regression_vs_random_forest"
        )
        self.assertEqual(family["baseline"]["model"]["name"], "logistic_regression")
        self.assertEqual(family["candidate"]["model"]["name"], "random_forest")

    def test_tampered_controls_pipelines_hashes_and_counts_are_rejected(self):
        original = self.plan()
        changes = [
            lambda p: p["settings"].update(random_seed=42),
            lambda p: p["settings"].update(numeric_columns=[]),
            lambda p: p.update(assessment_sha256="0" * 64),
            lambda p: p.update(research_sha256="0" * 64),
            lambda p: p.update(reference_pipeline_sha256="0" * 64),
            lambda p: p.update(planned_evaluations=4),
            lambda p: p["comparisons"][0]["candidate"]["model"][
                "hyperparameters"
            ].update(C=2.0),
            lambda p: p["comparisons"].reverse(),
        ]
        for change in changes:
            changed = deepcopy(original)
            change(changed)
            with self.assertRaises(ValueError):
                self.validate(changed)

    def test_changed_source_is_detected(self):
        plan = self.plan()
        reference = deepcopy(self.reference)
        reference["model"]["hyperparameters"]["C"] = 2.0
        with self.assertRaises(ValueError):
            validate_comparison_plan(
                plan, self.research, self.assessment, reference
            )

        research = deepcopy(self.research)
        research["limitations"] = ["A changed limitation."]
        with self.assertRaises(ValueError):
            validate_comparison_plan(
                plan, research, self.assessment, self.reference
            )

    def test_nonfinite_and_extra_plan_fields_are_rejected(self):
        for field, value in [
            ("timeout_seconds", float("nan")),
            ("measured_f1", 0.99),
        ]:
            changed = self.plan()
            changed[field] = value
            with self.assertRaises(ValueError):
                self.validate(changed)

    def test_planning_does_not_fit_models(self):
        with patch(
            "sklearn.pipeline.Pipeline.fit",
            side_effect=AssertionError("Planner attempted model fitting"),
        ) as fit:
            plan = self.plan()
            self.validate(plan)
        fit.assert_not_called()

    def test_inputs_and_returned_variants_are_independent(self):
        original = deepcopy((
            self.research, self.assessment, self.reference
        ))
        plan = self.plan()
        plan["comparisons"][0]["baseline"]["model"]["hyperparameters"]["C"] = 9
        plan["settings"]["numeric_columns"].clear()
        self.assertEqual(
            (self.research, self.assessment, self.reference), original
        )
        fresh = self.plan()
        self.assertEqual(fresh["settings"]["numeric_columns"], ["value"])
        self.assertEqual(
            fresh["comparisons"][0]["candidate"]["model"]["hyperparameters"]["C"],
            self.reference["model"]["hyperparameters"]["C"],
        )


if __name__ == "__main__":
    unittest.main()
