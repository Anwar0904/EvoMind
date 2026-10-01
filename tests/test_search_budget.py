import json
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from backend.evolution.search import run_population_search


EXAMPLE_PATH = (
    Path(__file__).resolve().parents[1]
    / "contracts"
    / "examples"
    / "pipeline.v1.json"
)


class SearchBudgetTests(unittest.TestCase):
    def setUp(self):
        self.parent = json.loads(EXAMPLE_PATH.read_text())
        self.X = pd.DataFrame({"value": [0, 1, 2, 3]})
        self.y = pd.Series([0, 0, 1, 1])
        self.options = {
            "offspring_per_parent": 1,
            "survivor_count": 1,
            "max_generations": 3,
            "numeric_columns": ["value"],
            "categorical_columns": [],
            "validation_fraction": 0.5,
            "random_seed": 42,
            "timeout_seconds": 5,
        }

    def pipeline(self, c):
        pipeline = deepcopy(self.parent)
        pipeline["model"]["hyperparameters"]["C"] = float(c)
        return pipeline

    @staticmethod
    def evaluate(pipelines, *args, **kwargs):
        return {
            "ranked": [
                {
                    "pipeline": deepcopy(pipeline),
                    "metrics": {"accuracy": 0.8, "f1_macro": 0.8},
                    "converged": True,
                    "warnings": [],
                }
                for pipeline in pipelines
            ],
            "failures": [],
        }

    def search(self, **extra):
        return run_population_search(
            [self.parent], self.X, self.y, **self.options, **extra
        )

    @patch("backend.evolution.search.evaluate_population")
    @patch("backend.evolution.search.build_next_population")
    def test_budget_truncates_first_population(self, build, evaluate):
        build.return_value = [self.pipeline(c) for c in (1, 2, 3)]
        evaluate.side_effect = self.evaluate

        result = self.search(max_evaluations=1)

        self.assertEqual(len(evaluate.call_args.args[0]), 1)
        self.assertEqual(result["total_evaluations"], 1)
        self.assertEqual(result["stop_reason"], "max_evaluations")
        self.assertEqual(len(result["history"]), 1)
        self.assertEqual(result["best_pipeline"], self.pipeline(1))

    @patch("backend.evolution.search.evaluate_population")
    @patch("backend.evolution.search.build_next_population")
    def test_budget_is_shared_across_generations(self, build, evaluate):
        build.side_effect = [
            [self.pipeline(1), self.pipeline(2)],
            [self.pipeline(2), self.pipeline(3), self.pipeline(4)],
        ]
        evaluate.side_effect = self.evaluate

        result = self.search(max_evaluations=3)

        self.assertEqual(
            [entry["new_evaluations"] for entry in result["history"]],
            [2, 1],
        )
        self.assertEqual(
            [entry["total_evaluations"] for entry in result["history"]],
            [2, 3],
        )
        self.assertEqual(result["stop_reason"], "max_evaluations")
        self.assertEqual(evaluate.call_count, 2)
        self.assertEqual(build.call_count, 2)

    @patch("backend.evolution.search.evaluate_population")
    @patch("backend.evolution.search.build_next_population")
    def test_cached_candidates_do_not_consume_budget(self, build, evaluate):
        build.return_value = [self.pipeline(1), self.pipeline(2)]
        evaluate.side_effect = self.evaluate

        result = self.search(max_evaluations=5)

        self.assertEqual(result["total_evaluations"], 2)
        self.assertEqual(result["stop_reason"], "max_generations")
        self.assertEqual(
            [entry["new_evaluations"] for entry in result["history"]],
            [2, 0, 0],
        )
        self.assertEqual(evaluate.call_count, 1)

    @patch("backend.evolution.search.evaluate_population")
    @patch("backend.evolution.search.build_next_population")
    def test_failed_attempt_consumes_budget(self, build, evaluate):
        build.return_value = [self.pipeline(1), self.pipeline(2)]

        def report(pipelines, *args, **kwargs):
            result = self.evaluate(pipelines[:1])
            result["failures"] = [{
                "pipeline": deepcopy(pipelines[1]),
                "error": "Timed out",
            }]
            return result

        evaluate.side_effect = report
        result = self.search(max_evaluations=2)

        self.assertEqual(result["total_evaluations"], 2)
        self.assertEqual(result["stop_reason"], "max_evaluations")
        self.assertEqual(
            len(result["history"][0]["population"]["failures"]), 1
        )
        self.assertEqual(evaluate.call_count, 1)

    @patch("backend.evolution.search.evaluate_population")
    @patch("backend.evolution.search.build_next_population")
    def test_invalid_budget_does_not_start_search(self, build, evaluate):
        for budget in (0, -1, True, 1.5, "3"):
            with self.subTest(budget=budget):
                with self.assertRaises(ValueError):
                    self.search(max_evaluations=budget)

        build.assert_not_called()
        evaluate.assert_not_called()


if __name__ == "__main__":
    unittest.main()
