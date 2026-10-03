from copy import deepcopy
import json
import unittest
from unittest.mock import patch

import test_experiment_planner as planner_tests
import test_comparison_supervisor as supervisor_tests
import test_adaptive_supervisor as adaptive_tests

from backend.agents.experiment_planner import (
    plan_research_comparisons,
    validate_comparison_plan,
)


class MultimodelPlanningTests(unittest.TestCase):
    def setUp(self):
        fixture = planner_tests.ExperimentPlannerTests(
            "test_complete_plan_has_valid_pipelines_and_exact_settings"
        )
        fixture.setUp()
        self.X = fixture.X
        self.y = fixture.y
        self.assessment = deepcopy(fixture.assessment)
        self.research = deepcopy(fixture.research)
        self.logistic = deepcopy(fixture.reference)
        self.reference = deepcopy(self.logistic)
        self.reference["model"] = {
            "name": "random_forest",
            "hyperparameters": {
                "n_estimators": 137,
                "max_depth": 7,
                "min_samples_leaf": 3,
                "max_features": "log2",
                "class_weight": "balanced",
                "random_state": 17,
            },
        }

    def plan(self):
        return plan_research_comparisons(
            self.research,
            self.assessment,
            self.reference,
            max_evaluations=6,
            timeout_seconds=10,
        )

    def pair(self, comparison):
        return next(
            pair for pair in self.plan()["comparisons"]
            if pair["comparison"] == comparison
        )

    def test_family_comparison_preserves_forest_reference_parameters(self):
        pair = self.pair("logistic_regression_vs_random_forest")
        self.assertEqual(pair["candidate"], self.reference)
        self.assertEqual(pair["baseline"]["preprocessing"], self.reference["preprocessing"])
        self.assertEqual(pair["baseline"]["model"], {
            "name": "logistic_regression",
            "hyperparameters": {
                "C": 1.0, "max_iter": 500, "class_weight": "balanced"
            },
        })

    def test_scaling_comparison_uses_two_logistic_counterparts(self):
        pair = self.pair("standard_scaling_vs_no_scaling")
        baseline = deepcopy(pair["baseline"])
        candidate = deepcopy(pair["candidate"])
        self.assertEqual(baseline["model"]["name"], "logistic_regression")
        self.assertEqual(candidate["model"], baseline["model"])
        self.assertEqual(baseline["preprocessing"]["numeric"]["scaler"], "none")
        self.assertEqual(candidate["preprocessing"]["numeric"]["scaler"], "standard")
        baseline["preprocessing"]["numeric"]["scaler"] = "standard"
        self.assertEqual(baseline, candidate)

    def test_class_weight_comparison_keeps_forest_family_and_other_settings(self):
        pair = self.pair("class_weight_none_vs_balanced")
        baseline = deepcopy(pair["baseline"])
        candidate = deepcopy(pair["candidate"])
        self.assertEqual(baseline["model"]["name"], "random_forest")
        self.assertIsNone(baseline["model"]["hyperparameters"]["class_weight"])
        self.assertEqual(candidate, self.reference)
        baseline["model"]["hyperparameters"]["class_weight"] = "balanced"
        self.assertEqual(baseline, candidate)

    def test_balanced_subsample_family_comparison_normalizes_both_weights(self):
        self.reference["model"]["hyperparameters"]["class_weight"] = "balanced_subsample"
        pair = self.pair("logistic_regression_vs_random_forest")
        self.assertIsNone(pair["baseline"]["model"]["hyperparameters"]["class_weight"])
        self.assertIsNone(pair["candidate"]["model"]["hyperparameters"]["class_weight"])
        expected = deepcopy(self.reference)
        expected["model"]["hyperparameters"]["class_weight"] = None
        self.assertEqual(pair["candidate"], expected)

    def test_inputs_and_planned_variants_remain_independent(self):
        original = deepcopy(self.reference)
        plan = self.plan()
        validate_comparison_plan(
            plan, self.research, self.assessment, self.reference
        )
        plan["comparisons"][0]["baseline"]["model"]["hyperparameters"]["C"] = 999
        self.assertEqual(self.reference, original)
        self.assertEqual(
            self.pair("standard_scaling_vs_no_scaling")["baseline"]["model"]["hyperparameters"]["C"],
            1.0,
        )

    def test_existing_logistic_family_recipe_is_preserved(self):
        plan = plan_research_comparisons(
            self.research, self.assessment, self.logistic
        )
        pair = next(
            pair for pair in plan["comparisons"]
            if pair["comparison"] == "logistic_regression_vs_random_forest"
        )
        self.assertEqual(pair["baseline"], self.logistic)
        self.assertEqual(pair["candidate"]["model"]["hyperparameters"]["n_estimators"], 100)
        self.assertEqual(pair["candidate"]["model"]["hyperparameters"]["random_state"], 17)

    def test_supervisor_accepts_forest_reference_and_persists_valid_comparison(self):
        fixture = supervisor_tests.ComparisonSupervisorTests(
            "test_complete_cycle_persists_and_reviews_verified_record"
        )
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        fixture.reference = deepcopy(self.reference)
        hypothesis = fixture.report["hypotheses"][0]
        hypothesis["comparison"] = "class_weight_none_vs_balanced"
        hypothesis["evidence_ids"] = ["target"]
        fixture.client.generate.return_value = json.dumps(fixture.report)
        with patch(
            supervisor_tests.WORKER,
            return_value=deepcopy(fixture.diagnostics),
        ):
            output = fixture.run_cycle()
        pair = output["plan"]["comparisons"][0]
        self.assertEqual(pair["baseline"]["model"]["name"], "random_forest")
        self.assertEqual(pair["candidate"]["model"]["name"], "random_forest")
        self.assertEqual(output["comparison_record"]["reference_pipeline"], self.reference)

    def test_forest_champion_reaches_next_adaptive_cycle(self):
        fixture = adaptive_tests.AdaptiveSupervisorTests(
            "test_random_forest_champion_updates_planning_reference"
        )
        fixture.setUp()
        with patch(
            adaptive_tests.WORKFLOW,
            side_effect=[
                fixture.cycle(0.8, model="random_forest"),
                fixture.cycle(0.8, model="random_forest"),
            ],
        ) as workflow:
            output = fixture.run_loop()
        self.assertEqual(workflow.call_args_list[1].args[2]["model"]["name"], "random_forest")
        self.assertEqual(output["stop_reason"], "patience")

    def test_tampered_forest_parameters_are_rejected(self):
        plan = self.plan()
        family = next(
            pair for pair in plan["comparisons"]
            if pair["comparison"] == "logistic_regression_vs_random_forest"
        )
        family["candidate"]["model"]["hyperparameters"]["n_estimators"] = 138
        with self.assertRaises(ValueError):
            validate_comparison_plan(
                plan, self.research, self.assessment, self.reference
            )


if __name__ == "__main__":
    unittest.main()
