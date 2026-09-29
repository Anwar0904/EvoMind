import json
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd

from backend.ai.search import run_evolution_round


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


if __name__ == "__main__":
    unittest.main()
