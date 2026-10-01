import json
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from backend.evolution.population import evaluate_population


EXAMPLE_PATH = (
    Path(__file__).resolve().parents[1]
    / "contracts"
    / "examples"
    / "pipeline.v1.json"
)


class PopulationTests(unittest.TestCase):
    def setUp(self):
        self.parent = json.loads(EXAMPLE_PATH.read_text(encoding="utf-8"))
        self.child = deepcopy(self.parent)
        self.child["model"]["hyperparameters"]["C"] = 0.1
        self.X = pd.DataFrame({"a": [0.0, 1.0]})
        self.y = pd.Series([0, 1])

    def evaluate(self, pipelines):
        return evaluate_population(
            pipelines,
            self.X,
            self.y,
            numeric_columns=["a"],
            categorical_columns=[],
            validation_fraction=0.2,
            random_seed=42,
            timeout_seconds=5,
        )

    @patch("backend.evolution.population.evaluate_with_diagnostics")
    def test_higher_f1_ranks_first(self, worker):
        worker.side_effect = [
            {"metrics": {"accuracy": 0.80, "f1_macro": 0.80}, "warnings": []},
            {"metrics": {"accuracy": 0.85, "f1_macro": 0.85}, "warnings": []},
        ]
        result = self.evaluate([self.parent, self.child])

        self.assertEqual(result["ranked"][0]["pipeline"], self.child)
        self.assertEqual(result["failures"], [])
        first, second = worker.call_args_list
        self.assertEqual(first.kwargs, second.kwargs)

    @patch("backend.evolution.population.evaluate_with_diagnostics")
    def test_duplicate_pipeline_is_evaluated_once(self, worker):
        worker.return_value = {"metrics": {"accuracy": 0.80, "f1_macro": 0.80}, "warnings": []}
        result = self.evaluate([self.parent, deepcopy(self.parent)])

        self.assertEqual(worker.call_count, 1)
        self.assertEqual(len(result["ranked"]), 1)

    @patch("backend.evolution.population.evaluate_with_diagnostics")
    def test_tie_preserves_input_order(self, worker):
        worker.return_value = {"metrics": {"accuracy": 0.80, "f1_macro": 0.80}, "warnings": []}
        result = self.evaluate([self.parent, self.child])

        self.assertEqual(result["ranked"][0]["pipeline"], self.parent)
        self.assertEqual(result["ranked"][1]["pipeline"], self.child)

    @patch("backend.evolution.population.evaluate_with_diagnostics")
    def test_timeout_does_not_stop_other_candidates(self, worker):
        worker.side_effect = [
            TimeoutError("Timed out"),
            {"metrics": {"accuracy": 0.85, "f1_macro": 0.85}, "warnings": []},
        ]
        result = self.evaluate([self.parent, self.child])

        self.assertEqual(result["ranked"][0]["pipeline"], self.child)
        self.assertEqual(len(result["failures"]), 1)
        self.assertEqual(result["failures"][0]["pipeline"], self.parent)

    @patch("backend.evolution.population.evaluate_with_diagnostics")
    def test_invalid_population_is_rejected_before_training(self, worker):
        for pipelines in ([], [self.parent, {}]):
            with self.subTest(pipelines=pipelines):
                with self.assertRaises(ValueError):
                    self.evaluate(pipelines)
        worker.assert_not_called()

    @patch("backend.evolution.population.evaluate_with_diagnostics")
    def test_invalid_score_is_not_ranked(self, worker):
        worker.return_value = {"metrics": {"accuracy": 0.80, "f1_macro": float("nan")}, "warnings": []}
        result = self.evaluate([self.parent])

        self.assertEqual(result["ranked"], [])
        self.assertEqual(len(result["failures"]), 1)


    @patch("backend.evolution.population.evaluate_with_diagnostics")
    def test_warning_stays_attached_to_its_pipeline(self, worker):
        warning = {
            "category": "ConvergenceWarning",
            "message": "Iteration limit reached",
        }
        worker.return_value = {
            "metrics": {"accuracy": 0.80, "f1_macro": 0.80},
            "warnings": [warning],
        }

        result = self.evaluate([self.parent])

        self.assertEqual(result["ranked"][0]["pipeline"], self.parent)
        self.assertEqual(result["ranked"][0]["warnings"], [warning])


if __name__ == "__main__":
    unittest.main()
