from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import pandas as pd

from backend.agents.adaptive_supervisor import run_adaptive_supervisor


WORKFLOW = "backend.agents.adaptive_supervisor.run_research_search_workflow"
ROOT = Path(__file__).resolve().parents[1]


class AdaptiveSupervisorTests(unittest.TestCase):
    def setUp(self):
        self.X = pd.DataFrame({"value": [1, 3, 2, 4, 5, 7, 6, 8]})
        self.y = pd.Series([0, 1] * 4, name="target")
        self.reference = json.loads(
            (ROOT / "contracts/examples/pipeline.v1.json").read_text(
                encoding="utf-8"
            )
        )
        self.client = Mock()
        self.assessments = object()
        self.comparisons = object()
        self.searches = object()

    def survivor(self, score, C=1, model="logistic_regression"):
        pipeline = deepcopy(self.reference)
        if model == "logistic_regression":
            pipeline["model"]["hyperparameters"]["C"] = C
        else:
            pipeline["model"] = {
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
        return {
            "pipeline": pipeline,
            "metrics": {"accuracy": score, "f1_macro": score},
            "converged": True,
        }

    def cycle(self, score=0.7, evaluations=3, C=1, model="logistic_regression"):
        return {
            "total_evaluations": evaluations,
            "search_record": {
                "result": {"survivors": [self.survivor(score, C, model)]}
            },
        }

    def run_loop(self, **changes):
        options = {
            "assessment_store": self.assessments,
            "comparison_store": self.comparisons,
            "search_store": self.searches,
            "dataset_version_id": "development-v1",
            "evaluation_protocol_id": "holdout-v1",
            "total_max_evaluations": 20,
            "comparison_max_evaluations": 2,
            "search_max_evaluations": 4,
            "max_cycles": 3,
            "patience": 1,
            "validation_fraction": 0.5,
            "random_seed": 17,
        }
        options.update(changes)
        return run_adaptive_supervisor(
            self.X, self.y, self.reference, self.client, **options
        )

    def test_repeated_equal_scores_stop_at_patience(self):
        with patch(WORKFLOW, side_effect=[self.cycle(), self.cycle()]) as workflow:
            output = self.run_loop()
        self.assertEqual(workflow.call_count, 2)
        self.assertEqual(output["stop_reason"], "patience")
        self.assertEqual(output["total_evaluations"], 6)
        self.assertEqual(output["cycles"][1]["stale_cycles"], 1)

    def test_measured_feedback_and_updated_reference_reach_next_cycle(self):
        with patch(
            WORKFLOW,
            side_effect=[self.cycle(0.7, C=2), self.cycle(0.8, C=3)],
        ) as workflow:
            output = self.run_loop(max_cycles=2)
        second = workflow.call_args_list[1]
        self.assertEqual(second.args[2]["model"]["hyperparameters"]["C"], 2)
        self.assertIn("0.700000", second.kwargs["objective"])
        self.assertIn("logistic_regression", second.kwargs["objective"])
        self.assertEqual(output["next_reference_pipeline"]["model"]["hyperparameters"]["C"], 3)
        self.assertEqual(output["best_observed"]["metrics"]["f1_macro"], 0.8)

    def test_improvement_resets_patience(self):
        cycles = [
            self.cycle(0.7), self.cycle(0.7),
            self.cycle(0.8), self.cycle(0.8),
        ]
        with patch(WORKFLOW, side_effect=cycles):
            output = self.run_loop(max_cycles=4, patience=2)
        self.assertEqual(output["stop_reason"], "max_cycles")
        self.assertEqual(
            [entry["stale_cycles"] for entry in output["cycles"]],
            [0, 1, 0, 1],
        )

    def test_exact_improvement_threshold_does_not_reset_patience(self):
        with patch(
            WORKFLOW,
            side_effect=[self.cycle(0.5), self.cycle(0.625)],
        ):
            output = self.run_loop(minimum_improvement=0.125)
        self.assertEqual(output["stop_reason"], "patience")
        self.assertEqual(output["best_observed"]["metrics"]["f1_macro"], 0.625)

    def test_remaining_budget_reduces_next_search_allocation(self):
        with patch(
            WORKFLOW, side_effect=[self.cycle(), self.cycle()]
        ) as workflow:
            output = self.run_loop(total_max_evaluations=6, patience=3)
        self.assertEqual(
            [call.kwargs["search_max_evaluations"] for call in workflow.call_args_list],
            [4, 1],
        )
        self.assertEqual(output["stop_reason"], "evaluation_budget")
        self.assertEqual(output["total_evaluations"], 6)

    def test_insufficient_remaining_budget_stops_before_another_cycle(self):
        with patch(WORKFLOW, return_value=self.cycle()) as workflow:
            output = self.run_loop(total_max_evaluations=5)
        workflow.assert_called_once()
        self.assertEqual(output["stop_reason"], "insufficient_remaining_budget")

    def test_cycle_limit_stops_without_additional_execution(self):
        with patch(WORKFLOW, return_value=self.cycle()) as workflow:
            output = self.run_loop(max_cycles=1)
        workflow.assert_called_once()
        self.assertEqual(output["stop_reason"], "max_cycles")

    def test_inconclusive_cycle_stops_without_search_champion(self):
        with patch(
            WORKFLOW,
            return_value={"total_evaluations": 2, "search_record": None},
        ) as workflow:
            output = self.run_loop()
        workflow.assert_called_once()
        self.assertEqual(output["stop_reason"], "no_conclusive_comparison")
        self.assertIsNone(output["best_observed"])

    def test_random_forest_champion_updates_planning_reference(self):
        with patch(
            WORKFLOW, return_value=self.cycle(0.8, model="random_forest")
        ):
            output = self.run_loop(max_cycles=1)
        self.assertEqual(output["best_observed"]["pipeline"]["model"]["name"], "random_forest")
        self.assertEqual(
            output["next_reference_pipeline"],
            output["best_observed"]["pipeline"],
        )
        self.assertIsNone(output["best_logistic_reference"])

    def test_lower_score_does_not_replace_best_observed(self):
        with patch(
            WORKFLOW, side_effect=[self.cycle(0.8, C=2), self.cycle(0.7, C=3)]
        ):
            output = self.run_loop()
        self.assertEqual(output["best_observed"]["metrics"]["f1_macro"], 0.8)
        self.assertEqual(output["next_reference_pipeline"]["model"]["hyperparameters"]["C"], 2)

    def test_invalid_loop_controls_start_no_workflow(self):
        for changes in (
            {"total_max_evaluations": True},
            {"total_max_evaluations": 2},
            {"max_cycles": 0},
            {"patience": 0},
            {"search_max_evaluations": 0},
            {"comparison_max_evaluations": True},
            {"minimum_improvement": float("nan")},
            {"minimum_improvement": -0.1},
            {"objective": " "},
            {"objective": "x" * 201},
        ):
            with self.subTest(changes=changes), patch(WORKFLOW) as workflow:
                with self.assertRaises(ValueError):
                    self.run_loop(**changes)
                workflow.assert_not_called()

    def test_invalid_reported_counts_are_rejected(self):
        for count in (True, 0, 7):
            with self.subTest(count=count), patch(
                WORKFLOW, return_value=self.cycle(evaluations=count)
            ):
                with self.assertRaisesRegex(ValueError, "evaluation count"):
                    self.run_loop(max_cycles=1)

    def test_execution_error_propagates_without_silent_retry(self):
        with patch(WORKFLOW, side_effect=RuntimeError("Cycle failed")) as workflow:
            with self.assertRaisesRegex(RuntimeError, "Cycle failed"):
                self.run_loop()
        workflow.assert_called_once()

    def test_inputs_and_returned_sections_are_independent(self):
        original_X = self.X.copy(deep=True)
        original_y = self.y.copy(deep=True)
        original_reference = deepcopy(self.reference)
        cycle = self.cycle()

        def mutate(X, y, reference, client, **kwargs):
            X.iloc[0, 0] = 999
            y.iloc[0] = 999
            reference["model"]["hyperparameters"]["C"] = 999
            return cycle

        with patch(WORKFLOW, side_effect=mutate):
            output = self.run_loop(max_cycles=1)
        pd.testing.assert_frame_equal(self.X, original_X)
        pd.testing.assert_series_equal(self.y, original_y)
        self.assertEqual(self.reference, original_reference)
        output["best_observed"]["metrics"]["f1_macro"] = 0
        self.assertEqual(cycle["search_record"]["result"]["survivors"][0]["metrics"]["f1_macro"], 0.7)

    def test_protocol_is_preserved_and_promotion_remains_disabled(self):
        with patch(WORKFLOW, return_value=self.cycle()) as workflow:
            output = self.run_loop(max_cycles=1)
        self.assertEqual(workflow.call_args.kwargs["random_seed"], 17)
        self.assertEqual(workflow.call_args.kwargs["validation_fraction"], 0.5)
        self.assertEqual(workflow.call_args.kwargs["max_hypotheses"], 1)
        self.assertFalse(output["promotion_allowed"])
        self.assertEqual(output["status"], "review_required")


if __name__ == "__main__":
    unittest.main()
