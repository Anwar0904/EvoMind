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


class SearchCrossoverTests(unittest.TestCase):
    def setUp(self):
        parent_a = json.loads(EXAMPLE_PATH.read_text())
        parent_b = deepcopy(parent_a)
        parent_b["model"]["hyperparameters"]["C"] = 10.0
        parent_b["preprocessing"]["numeric"]["scaler"] = "none"
        self.parents = [parent_a, parent_b]
        self.X = pd.DataFrame({"value": [0, 1, 2, 3]})
        self.y = pd.Series([0, 0, 1, 1])
        self.options = {
            "offspring_per_parent": 1,
            "survivor_count": 2,
            "max_generations": 2,
            "numeric_columns": ["value"],
            "categorical_columns": [],
            "validation_fraction": 0.5,
            "random_seed": 42,
            "timeout_seconds": 5,
        }

    @staticmethod
    def evaluate(pipelines, *args, **kwargs):
        scores = {
            (1.0, "standard"): 0.8,
            (10.0, "none"): 0.7,
            (1.0, "none"): 0.6,
            (10.0, "standard"): 0.95,
        }
        ranked = []
        for pipeline in pipelines:
            combination = (
                pipeline["model"]["hyperparameters"]["C"],
                pipeline["preprocessing"]["numeric"]["scaler"],
            )
            score = scores[combination]
            ranked.append({
                "pipeline": deepcopy(pipeline),
                "metrics": {"accuracy": score, "f1_macro": score},
                "converged": True,
                "warnings": [],
            })
        return {"ranked": ranked, "failures": []}

    @patch("backend.evolution.generation.generate_offspring", return_value=[])
    @patch("backend.evolution.search.evaluate_population")
    def test_crossover_child_wins_and_is_cached(self, evaluate, mutation):
        evaluate.side_effect = self.evaluate
        result = run_population_search(
            self.parents, self.X, self.y,
            crossover_per_pair=2,
            **self.options,
        )

        best = result["best_pipeline"]
        self.assertEqual(best["model"]["hyperparameters"]["C"], 10.0)
        self.assertEqual(best["preprocessing"]["numeric"]["scaler"], "standard")
        self.assertEqual(
            [entry["new_evaluations"] for entry in result["history"]],
            [4, 0],
        )
        self.assertEqual(evaluate.call_count, 1)

    @patch("backend.evolution.generation.generate_crossover")
    @patch("backend.evolution.generation.generate_offspring", return_value=[])
    @patch("backend.evolution.search.evaluate_population")
    def test_crossover_is_disabled_by_default(
        self, evaluate, mutation, crossover
    ):
        evaluate.side_effect = self.evaluate
        result = run_population_search(
            self.parents, self.X, self.y, **self.options
        )

        crossover.assert_not_called()
        self.assertEqual(
            result["best_pipeline"]["model"]["hyperparameters"]["C"], 1.0
        )

    @patch("backend.evolution.search.build_next_population")
    @patch("backend.evolution.search.evaluate_population")
    def test_invalid_crossover_budget_does_not_start_search(
        self, evaluate, build
    ):
        for count in (-1, True, 1.5, "2"):
            with self.subTest(count=count):
                with self.assertRaises(ValueError):
                    run_population_search(
                        self.parents, self.X, self.y,
                        crossover_per_pair=count,
                        **self.options,
                    )

        build.assert_not_called()
        evaluate.assert_not_called()


if __name__ == "__main__":
    unittest.main()
