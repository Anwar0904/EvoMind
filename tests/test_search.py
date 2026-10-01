import json
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd

from backend.ai.search import run_evolution_round, run_evolution_search


EXAMPLE_PATH = (
    Path(__file__).resolve().parents[1]
    / "contracts"
    / "examples"
    / "pipeline.v1.json"
)


class EvolutionRoundTests(unittest.TestCase):
    def setUp(self):
        self.current = json.loads(EXAMPLE_PATH.read_text(encoding="utf-8"))
        self.candidate = deepcopy(self.current)
        self.candidate["model"]["hyperparameters"]["C"] = 0.1
        self.client = Mock()
        self.client.generate.return_value = json.dumps(self.candidate)
        self.X = pd.DataFrame({"a": [0.0, 1.0]})
        self.y = pd.Series([0, 1])

    def run_round(self):
        return run_evolution_round(
            self.client,
            self.current,
            "Improve macro F1",
            self.X,
            self.y,
            numeric_columns=["a"],
            categorical_columns=[],
            validation_fraction=0.2,
            random_seed=42,
            timeout_seconds=5,
        )

    @patch("backend.ai.search.evaluate_with_timeout")
    def test_better_candidate_advances(self, evaluate):
        evaluate.side_effect = [
            {"accuracy": 0.80, "f1_macro": 0.80},
            {"accuracy": 0.85, "f1_macro": 0.85},
        ]

        result = self.run_round()

        self.assertTrue(result["selection"]["accepted"])
        self.assertEqual(result["selection"]["pipeline"], self.candidate)
        self.assertEqual(evaluate.call_count, 2)
        first, second = evaluate.call_args_list
        self.assertEqual(first.args[0], self.current)
        self.assertEqual(second.args[0], self.candidate)
        self.assertEqual(first.kwargs, second.kwargs)

    @patch("backend.ai.search.evaluate_with_timeout")
    def test_worse_candidate_does_not_advance(self, evaluate):
        evaluate.side_effect = [
            {"accuracy": 0.85, "f1_macro": 0.85},
            {"accuracy": 0.80, "f1_macro": 0.80},
        ]

        result = self.run_round()

        self.assertFalse(result["selection"]["accepted"])
        self.assertEqual(result["selection"]["pipeline"], self.current)

    @patch("backend.ai.search.evaluate_with_timeout")
    def test_invalid_proposal_is_not_evaluated(self, evaluate):
        self.client.generate.return_value = '{"unsupported": true}'

        with self.assertRaisesRegex(ValueError, "proposed pipeline is invalid"):
            self.run_round()

        evaluate.assert_not_called()


    @patch("backend.ai.search.run_evolution_round")
    def test_winner_becomes_next_round_start(self, run_round):
        winner = deepcopy(self.current)
        winner["model"]["hyperparameters"]["C"] = 0.5
        loser = deepcopy(self.current)
        loser["model"]["hyperparameters"]["C"] = 0.1
        run_round.side_effect = [
            {
                "candidate": winner,
                "comparison": {},
                "selection": {
                    "pipeline": winner,
                    "accepted": True,
                    "f1_macro_gain": 0.02,
                },
            },
            {
                "candidate": loser,
                "comparison": {},
                "selection": {
                    "pipeline": winner,
                    "accepted": False,
                    "f1_macro_gain": -0.01,
                },
            },
        ]

        result = run_evolution_search(
            self.client,
            self.current,
            "Improve macro F1",
            self.X,
            self.y,
            numeric_columns=["a"],
            categorical_columns=[],
            validation_fraction=0.2,
            random_seed=42,
            timeout_seconds=5,
            max_rounds=2,
        )

        self.assertEqual(run_round.call_count, 2)
        self.assertEqual(run_round.call_args_list[0].args[1], self.current)
        self.assertEqual(run_round.call_args_list[1].args[1], winner)
        second_objective = run_round.call_args_list[1].args[2]
        self.assertIn("Previously proposed pipelines", second_objective)
        self.assertIn('"C": 0.5', second_objective)
        self.assertEqual(result["best_pipeline"], winner)
        self.assertEqual([item["round"] for item in result["history"]], [1, 2])

    @patch("backend.ai.search.run_evolution_round")
    def test_invalid_round_limit_is_rejected_before_work(self, run_round):
        for invalid in (0, -1, True, 1.5):
            with self.subTest(max_rounds=invalid):
                with self.assertRaisesRegex(ValueError, "max_rounds"):
                    run_evolution_search(
                        self.client,
                        self.current,
                        "Improve macro F1",
                        self.X,
                        self.y,
                        numeric_columns=["a"],
                        categorical_columns=[],
                        validation_fraction=0.2,
                        random_seed=42,
                        timeout_seconds=5,
                        max_rounds=invalid,
                    )
        run_round.assert_not_called()


    @patch("backend.ai.search.evaluate_with_timeout")
    def test_duplicate_proposal_skips_retraining(self, evaluate):
        evaluate.side_effect = [
            {"accuracy": 0.85, "f1_macro": 0.85},
            {"accuracy": 0.80, "f1_macro": 0.80},
        ]

        result = run_evolution_search(
            self.client,
            self.current,
            "Improve macro F1",
            self.X,
            self.y,
            numeric_columns=["a"],
            categorical_columns=[],
            validation_fraction=0.2,
            random_seed=42,
            timeout_seconds=5,
            max_rounds=2,
        )

        self.assertEqual(evaluate.call_count, 2)
        self.assertEqual(
            [entry["status"] for entry in result["history"]],
            ["evaluated", "skipped_duplicate"],
        )
        self.assertIsNone(result["history"][1]["comparison"])
        self.assertEqual(result["best_pipeline"], self.current)


if __name__ == "__main__":
    unittest.main()
