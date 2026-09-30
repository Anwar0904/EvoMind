import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd

from backend.evolution.search import run_population_search


EXAMPLE_PATH = (
    Path(__file__).resolve().parents[1]
    / "contracts"
    / "examples"
    / "pipeline.v1.json"
)


class PopulationSearchTests(unittest.TestCase):
    def setUp(self):
        self.parent = json.loads(EXAMPLE_PATH.read_text(encoding="utf-8"))
        self.X = pd.DataFrame({"a": [0.0, 1.0]})
        self.y = pd.Series([0, 1])

    def search(self, **overrides):
        options = {
            "offspring_per_parent": 6,
            "survivor_count": 2,
            "max_generations": 2,
            "numeric_columns": ["a"],
            "categorical_columns": [],
            "validation_fraction": 0.2,
            "random_seed": 42,
            "timeout_seconds": 5,
        }
        options.update(overrides)
        return run_population_search(
            [self.parent], self.X, self.y, **options
        )

    @staticmethod
    def measured_result(pipeline, *args, **kwargs):
        c = pipeline["model"]["hyperparameters"]["C"]
        score = {0.01: 0.70, 0.1: 0.85, 0.5: 0.95, 1.0: 0.80, 10.0: 0.90, 100.0: 0.60}[c]
        return {
            "metrics": {"accuracy": score, "f1_macro": score},
            "converged": True,
            "warnings": [],
        }

    @patch("backend.evolution.population.evaluate_with_diagnostics")
    def test_generations_select_winners_without_retraining_duplicates(self, worker):
        worker.side_effect = self.measured_result
        result = self.search()

        self.assertEqual(len(result["history"]), 2)
        self.assertEqual(
            result["best_pipeline"]["model"]["hyperparameters"]["C"], 10.0
        )
        self.assertEqual(
            [entry["new_evaluations"] for entry in result["history"]],
            [7, 4],
        )
        keys = [
            json.dumps(call.args[0], sort_keys=True)
            for call in worker.call_args_list
        ]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertTrue(all(
            call.kwargs["random_seed"] == 42
            for call in worker.call_args_list
        ))

    @patch("backend.evolution.population.evaluate_with_diagnostics")
    def test_failed_configuration_is_not_retried_in_later_generation(self, worker):
        def evaluate(pipeline, *args, **kwargs):
            if pipeline["model"]["hyperparameters"]["C"] == 0.01:
                raise RuntimeError("Training failed")
            return self.measured_result(pipeline)

        worker.side_effect = evaluate
        result = self.search()

        attempts = [
            call for call in worker.call_args_list
            if call.args[0]["model"]["hyperparameters"]["C"] == 0.01
        ]
        self.assertEqual(len(attempts), 1)
        self.assertTrue(result["history"][0]["population"]["failures"])

    @patch("backend.evolution.population.evaluate_with_diagnostics")
    def test_invalid_budgets_do_not_start_evaluation(self, worker):
        for options in (
            {"max_generations": 0},
            {"survivor_count": True},
            {"offspring_per_parent": -1},
            {"random_seed": True},
        ):
            with self.subTest(options=options):
                with self.assertRaises(ValueError):
                    self.search(**options)
        worker.assert_not_called()

    @patch("backend.evolution.population.evaluate_with_diagnostics")
    def test_no_converged_candidates_stops_search(self, worker):
        worker.return_value = {
            "metrics": {"accuracy": 0.80, "f1_macro": 0.80},
            "converged": False,
            "warnings": [],
        }
        with self.assertRaisesRegex(ValueError, "No converged candidates"):
            self.search()


    @patch("backend.evolution.population.evaluate_with_diagnostics")
    def test_llm_candidate_can_win(self, worker):
        worker.side_effect = self.measured_result
        child = json.loads(json.dumps(self.parent))
        child["model"]["hyperparameters"]["C"] = 0.5
        client = Mock()
        client.generate.return_value = json.dumps(child)

        result = self.search(max_generations=1, llm_client=client)

        self.assertEqual(result["best_pipeline"], child)
        self.assertEqual(worker.call_count, 8)
        self.assertEqual(
            result["history"][0]["llm_attempts"][0]["status"], "proposed"
        )

    @patch("backend.evolution.population.evaluate_with_diagnostics")
    def test_llm_failure_leaves_mutation_search_working(self, worker):
        worker.side_effect = self.measured_result
        client = Mock()
        client.generate.side_effect = RuntimeError("Model unavailable")

        result = self.search(max_generations=1, llm_client=client)

        self.assertEqual(
            result["best_pipeline"]["model"]["hyperparameters"]["C"], 10.0
        )
        self.assertEqual(
            result["history"][0]["llm_attempts"][0]["status"], "failed"
        )
        self.assertEqual(worker.call_count, 7)

    @patch("backend.evolution.population.evaluate_with_diagnostics")
    def test_llm_and_mutation_duplicate_is_evaluated_once(self, worker):
        worker.side_effect = self.measured_result
        child = json.loads(json.dumps(self.parent))
        child["model"]["hyperparameters"]["C"] = 10.0
        client = Mock()
        client.generate.return_value = json.dumps(child)

        result = self.search(max_generations=1, llm_client=client)

        self.assertEqual(worker.call_count, 7)
        self.assertEqual(result["history"][0]["new_evaluations"], 7)


if __name__ == "__main__":
    unittest.main()
