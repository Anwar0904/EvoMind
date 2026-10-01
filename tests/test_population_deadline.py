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


class PopulationDeadlineTests(unittest.TestCase):
    def setUp(self):
        first = json.loads(EXAMPLE_PATH.read_text())
        second = deepcopy(first)
        second["model"]["hyperparameters"]["C"] = 10.0
        self.pipelines = [first, second]
        self.X = pd.DataFrame({"value": [0, 1, 2, 3]})
        self.y = pd.Series([0, 0, 1, 1])
        self.options = {
            "numeric_columns": ["value"],
            "categorical_columns": [],
            "validation_fraction": 0.5,
            "random_seed": 42,
            "timeout_seconds": 5,
        }

    def evaluate(self, deadline):
        return evaluate_population(
            self.pipelines, self.X, self.y,
            deadline_at=deadline,
            **self.options,
        )

    @patch("backend.evolution.population.evaluate_with_diagnostics")
    @patch("backend.evolution.population.perf_counter", return_value=10)
    def test_expired_deadline_starts_no_worker(self, clock, worker):
        result = self.evaluate(10)

        worker.assert_not_called()
        self.assertEqual(result["attempted_evaluations"], 0)
        self.assertEqual(result["unevaluated_count"], 2)
        self.assertTrue(result["deadline_exhausted"])
        self.assertEqual(result["ranked"], [])

    @patch("backend.evolution.population.evaluate_with_diagnostics")
    @patch("backend.evolution.population.perf_counter")
    def test_remaining_time_caps_worker_and_stops_next_candidate(
        self, clock, worker
    ):
        clock.side_effect = [10, 12, 12]
        worker.return_value = {
            "metrics": {"accuracy": 0.8, "f1_macro": 0.8},
            "converged": True,
            "warnings": [],
        }

        result = self.evaluate(12)

        self.assertEqual(worker.call_count, 1)
        self.assertEqual(worker.call_args.kwargs["timeout_seconds"], 2)
        self.assertEqual(result["attempted_evaluations"], 1)
        self.assertEqual(result["unevaluated_count"], 1)
        self.assertTrue(result["deadline_exhausted"])
        self.assertEqual(len(result["ranked"]), 1)

    @patch("backend.evolution.population.evaluate_with_diagnostics")
    @patch("backend.evolution.population.perf_counter", return_value=10)
    def test_generous_deadline_preserves_normal_worker_timeout(
        self, clock, worker
    ):
        worker.return_value = {
            "metrics": {"accuracy": 0.8, "f1_macro": 0.8},
            "converged": True,
            "warnings": [],
        }

        result = self.evaluate(100)

        self.assertEqual(worker.call_count, 2)
        for call in worker.call_args_list:
            self.assertEqual(call.kwargs["timeout_seconds"], 5)
        self.assertEqual(result["attempted_evaluations"], 2)
        self.assertEqual(result["unevaluated_count"], 0)
        self.assertFalse(result["deadline_exhausted"])

    @patch("backend.evolution.population.evaluate_with_diagnostics")
    @patch("backend.evolution.population.perf_counter")
    def test_timed_out_attempt_counts_but_unstarted_candidate_does_not(
        self, clock, worker
    ):
        clock.side_effect = [10, 12, 12]
        worker.side_effect = TimeoutError("Time limit reached")

        result = self.evaluate(12)

        self.assertEqual(result["attempted_evaluations"], 1)
        self.assertEqual(result["unevaluated_count"], 1)
        self.assertEqual(len(result["failures"]), 1)
        self.assertEqual(result["ranked"], [])

    @patch("backend.evolution.population.evaluate_with_diagnostics")
    def test_invalid_deadline_is_rejected(self, worker):
        for deadline in (True, "12", float("nan"), float("inf")):
            with self.subTest(deadline=deadline):
                with self.assertRaises(ValueError):
                    self.evaluate(deadline)

        worker.assert_not_called()


if __name__ == "__main__":
    unittest.main()
