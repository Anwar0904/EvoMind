import json
import unittest
from copy import deepcopy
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


class SearchDeadlineTests(unittest.TestCase):
    def setUp(self):
        self.parent = json.loads(EXAMPLE_PATH.read_text())
        self.child = deepcopy(self.parent)
        self.child["model"]["hyperparameters"]["C"] = 10.0
        self.X = pd.DataFrame({"value": [0, 1, 2, 3]})
        self.y = pd.Series([0, 0, 1, 1])
        self.now = 0.0
        self.options = {
            "offspring_per_parent": 1,
            "survivor_count": 1,
            "max_generations": 3,
            "numeric_columns": ["value"],
            "categorical_columns": [],
            "validation_fraction": 0.5,
            "random_seed": 42,
            "timeout_seconds": 5,
            "search_timeout_seconds": 10,
        }

    def search(self, **extra):
        options = {**self.options, **extra}
        return run_population_search(
            [self.parent], self.X, self.y, **options
        )

    def report(self):
        return {
            "ranked": [{
                "pipeline": deepcopy(self.parent),
                "metrics": {"accuracy": 0.8, "f1_macro": 0.8},
                "converged": True,
                "warnings": [],
            }],
            "failures": [],
            "attempted_evaluations": 1,
            "unevaluated_count": 1,
            "deadline_exhausted": True,
        }

    @patch("backend.evolution.search.evaluate_population")
    @patch("backend.evolution.search.build_next_population")
    @patch("backend.evolution.search.perf_counter")
    def test_partial_evaluation_returns_winner_and_actual_count(
        self, clock, build, evaluate
    ):
        clock.side_effect = lambda: self.now
        build.return_value = [self.parent, self.child]

        def run(*args, **kwargs):
            self.assertEqual(kwargs["deadline_at"], 10)
            self.now = 10
            return self.report()

        evaluate.side_effect = run
        result = self.search(max_evaluations=5)

        self.assertEqual(result["best_pipeline"], self.parent)
        self.assertEqual(result["total_evaluations"], 1)
        self.assertEqual(result["history"][0]["new_evaluations"], 1)
        self.assertEqual(result["stop_reason"], "search_timeout")
        self.assertEqual(result["duration_seconds"], 10)
        self.assertEqual(evaluate.call_count, 1)

    @patch("backend.evolution.search.generate_llm_offspring")
    @patch("backend.evolution.search.evaluate_population")
    @patch("backend.evolution.search.build_next_population")
    @patch("backend.evolution.search.perf_counter")
    def test_llm_and_evaluation_receive_same_deadline(
        self, clock, build, evaluate, proposals
    ):
        clock.side_effect = lambda: self.now
        build.return_value = [self.parent]

        def propose(*args, **kwargs):
            self.assertEqual(kwargs["deadline_at"], 10)
            self.now = 3
            return {"candidates": [], "attempts": []}

        def run(*args, **kwargs):
            self.assertEqual(kwargs["deadline_at"], 10)
            self.assertEqual(self.now, 3)
            self.now = 10
            return self.report()

        proposals.side_effect = propose
        evaluate.side_effect = run
        result = self.search(llm_client=Mock())

        self.assertEqual(result["stop_reason"], "search_timeout")
        self.assertEqual(proposals.call_count, 1)
        self.assertEqual(evaluate.call_count, 1)

    @patch("backend.evolution.search.evaluate_population")
    @patch("backend.evolution.search.build_next_population")
    @patch("backend.evolution.search.perf_counter")
    def test_expiry_before_generation_starts_no_work(
        self, clock, build, evaluate
    ):
        clock.side_effect = [0, 10]

        with self.assertRaisesRegex(TimeoutError, "eligible result"):
            self.search()

        build.assert_not_called()
        evaluate.assert_not_called()

    @patch("backend.evolution.search.evaluate_population")
    @patch("backend.evolution.search.build_next_population")
    @patch("backend.evolution.search.perf_counter")
    def test_expiry_without_eligible_candidate_raises_timeout(
        self, clock, build, evaluate
    ):
        clock.side_effect = lambda: self.now
        build.return_value = [self.parent]

        def run(*args, **kwargs):
            self.now = 10
            return {
                "ranked": [],
                "failures": [{
                    "pipeline": self.parent,
                    "error": "Time limit reached",
                }],
                "attempted_evaluations": 1,
                "unevaluated_count": 0,
                "deadline_exhausted": True,
            }

        evaluate.side_effect = run
        with self.assertRaisesRegex(TimeoutError, "eligible result"):
            self.search()

    @patch("backend.evolution.search.evaluate_population")
    @patch("backend.evolution.search.build_next_population")
    @patch("backend.evolution.search.perf_counter", return_value=0)
    def test_generation_limit_can_finish_before_deadline(
        self, clock, build, evaluate
    ):
        build.return_value = [self.parent]
        report = self.report()
        report["deadline_exhausted"] = False
        report["unevaluated_count"] = 0
        evaluate.return_value = report

        result = self.search()

        self.assertEqual(result["stop_reason"], "max_generations")
        self.assertEqual(result["total_evaluations"], 1)
        self.assertEqual(len(result["history"]), 3)
        self.assertEqual(evaluate.call_count, 1)

    @patch("backend.evolution.search.build_next_population")
    def test_invalid_time_budget_starts_no_generation(self, build):
        for seconds in (0, -1, True, "10", float("nan"), float("inf")):
            with self.subTest(seconds=seconds):
                with self.assertRaises(ValueError):
                    self.search(search_timeout_seconds=seconds)

        build.assert_not_called()


if __name__ == "__main__":
    unittest.main()
