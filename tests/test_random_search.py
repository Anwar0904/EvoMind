from copy import deepcopy
import json
import unittest
from unittest.mock import patch

import test_experiment_planner as planner_tests

from backend.evolution.random_search import (
    random_search_candidates, run_random_search,
)
from backend.ml.validation import validate_pipeline


class RandomSearchTests(unittest.TestCase):
    def setUp(self):
        fixture = planner_tests.ExperimentPlannerTests(
            "test_complete_plan_has_valid_pipelines_and_exact_settings"
        )
        fixture.setUp()
        self.reference = deepcopy(fixture.reference)
        self.X = fixture.X.copy(deep=True)
        self.y = fixture.y.copy(deep=True)
        self.diagnostics = {
            "metrics": {"accuracy": 0.75, "f1_macro": 0.7},
            "converged": True,
            "warnings": [],
        }

    def run_search(self, **options):
        arguments = {
            "numeric_columns": ["value"],
            "categorical_columns": [],
            "max_evaluations": 3,
            "sampling_seed": 11,
            "random_seed": 17,
            "validation_fraction": 0.5,
            "timeout_seconds": 30,
            "search_timeout_seconds": 120,
        }
        arguments.update(options)
        return run_random_search(
            self.reference, self.X, self.y, **arguments
        )

    def worker(self, **options):
        return patch(
            "backend.agents.comparison_execution.evaluate_with_diagnostics",
            **options,
        )

    def test_sampling_is_reproducible_and_reference_is_first(self):
        first = random_search_candidates(self.reference, random_seed=11)
        second = random_search_candidates(self.reference, random_seed=11)
        other = random_search_candidates(self.reference, random_seed=12)
        self.assertEqual(first, second)
        self.assertEqual(first[0], self.reference)
        self.assertNotEqual(first[1:], other[1:])

    def test_logistic_grid_is_unique_valid_and_keeps_iteration_limit(self):
        candidates = random_search_candidates(self.reference, random_seed=11)
        self.assertEqual(len(candidates), 20)
        keys = {json.dumps(item, sort_keys=True) for item in candidates}
        self.assertEqual(len(keys), 20)
        for item in candidates:
            self.assertFalse(validate_pipeline(item))
            self.assertEqual(
                item["model"]["hyperparameters"]["max_iter"],
                self.reference["model"]["hyperparameters"]["max_iter"],
            )

    def test_off_grid_reference_values_remain_available(self):
        self.reference["model"]["hyperparameters"]["C"] = 0.3
        candidates = random_search_candidates(self.reference, random_seed=11)
        self.assertEqual(len(candidates), 24)
        retained = [
            item for item in candidates
            if item["model"]["hyperparameters"]["C"] == 0.3
        ]
        self.assertEqual(len(retained), 4)

    def test_forest_grid_is_unique_and_keeps_model_seed(self):
        self.reference["model"] = {
            "name": "random_forest",
            "hyperparameters": {
                "n_estimators": 100, "max_depth": None,
                "min_samples_leaf": 1, "max_features": "sqrt",
                "class_weight": None, "random_state": 91,
            },
        }
        candidates = random_search_candidates(self.reference, random_seed=11)
        self.assertEqual(len(candidates), 648)
        self.assertEqual(
            len({json.dumps(item, sort_keys=True) for item in candidates}), 648
        )
        for item in candidates:
            self.assertFalse(validate_pipeline(item))
            self.assertEqual(
                item["model"]["hyperparameters"]["random_state"], 91
            )

    def test_exact_budget_and_controls_reach_workers(self):
        with self.worker(return_value=self.diagnostics) as worker:
            result = self.run_search()
        self.assertEqual(worker.call_count, 3)
        self.assertEqual(result["total_evaluations"], 3)
        self.assertEqual(result["stop_reason"], "max_evaluations")
        self.assertFalse(result["promotion_allowed"])
        for call in worker.call_args_list:
            self.assertEqual(call.kwargs["random_seed"], 17)
            self.assertEqual(call.kwargs["validation_fraction"], 0.5)
            self.assertEqual(call.kwargs["numeric_columns"], ["value"])

    def test_nonconverged_high_score_is_excluded_from_ranking(self):
        items = []
        for score, converged in ((0.5, True), (0.99, False), (0.8, True)):
            item = deepcopy(self.diagnostics)
            item["metrics"]["f1_macro"] = score
            item["converged"] = converged
            items.append(item)
        with self.worker(side_effect=items):
            result = self.run_search()
        self.assertEqual(result["completed_evaluations"], 3)
        self.assertEqual(len(result["ranked"]), 2)
        self.assertEqual(result["best_metrics"]["f1_macro"], 0.8)

    def test_failed_fit_consumes_budget_without_retry(self):
        with self.worker(
            side_effect=[TimeoutError("limit"), self.diagnostics, self.diagnostics]
        ) as worker:
            result = self.run_search()
        self.assertEqual(worker.call_count, 3)
        self.assertEqual(result["failed_evaluations"], 1)
        self.assertIsNone(result["evaluations"][0]["metrics"])
        self.assertEqual(
            result["evaluations"][0]["error"]["code"], "TIMEOUT_EXCEEDED"
        )

    def test_all_failed_fits_have_no_best_pipeline(self):
        with self.worker(side_effect=RuntimeError("unavailable")):
            result = self.run_search()
        self.assertIsNone(result["best_pipeline"])
        self.assertIsNone(result["best_metrics"])
        self.assertEqual(result["ranked"], [])
        self.assertEqual(result["failed_evaluations"], 3)

    def test_search_space_exhaustion_stops_without_duplicates(self):
        with self.worker(return_value=self.diagnostics) as worker:
            result = self.run_search(max_evaluations=25)
        self.assertEqual(worker.call_count, 20)
        self.assertEqual(result["stop_reason"], "search_space_exhausted")
        self.assertEqual(
            len({item["pipeline_sha256"] for item in result["evaluations"]}), 20
        )

    def test_deadline_stops_and_caps_remaining_fit_timeout(self):
        with self.worker(return_value=self.diagnostics) as worker:
            with patch(
                "backend.evolution.random_search.perf_counter",
                side_effect=[0, 1, 11, 12],
            ):
                result = self.run_search(search_timeout_seconds=10)
        self.assertEqual(worker.call_count, 1)
        self.assertEqual(worker.call_args.kwargs["timeout_seconds"], 9)
        self.assertEqual(result["stop_reason"], "search_timeout")

    def test_invalid_controls_start_no_worker(self):
        invalid = (
            {"max_evaluations": True}, {"max_evaluations": 0},
            {"sampling_seed": True}, {"random_seed": -1},
            {"timeout_seconds": float("inf")},
            {"search_timeout_seconds": 0},
            {"validation_fraction": True},
            {"numeric_columns": ["missing"]},
        )
        with self.worker(return_value=self.diagnostics) as worker:
            for options in invalid:
                with self.subTest(options=options):
                    with self.assertRaises(ValueError):
                        self.run_search(**options)
        worker.assert_not_called()

    def test_results_and_inputs_are_independent_and_finite_json(self):
        original = deepcopy(self.reference)
        with self.worker(return_value=self.diagnostics):
            result = self.run_search()
        result["best_pipeline"]["model"]["hyperparameters"]["C"] = 999
        result["ranked"][0]["warnings"].append(
            {"category": "Example", "message": "changed"}
        )
        self.assertEqual(self.reference, original)
        self.assertEqual(self.diagnostics["warnings"], [])
        self.assertEqual(result["evaluations"][0]["warnings"], [])
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)


if __name__ == "__main__":
    unittest.main()
