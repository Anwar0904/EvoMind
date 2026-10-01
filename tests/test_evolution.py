import json
import unittest
from copy import deepcopy
from pathlib import Path

from backend.ai.evolution import select_better_pipeline


EXAMPLE_PATH = (
    Path(__file__).resolve().parents[1]
    / "contracts"
    / "examples"
    / "pipeline.v1.json"
)


class EvolutionSelectionTests(unittest.TestCase):
    def setUp(self):
        self.current = json.loads(EXAMPLE_PATH.read_text(encoding="utf-8"))
        self.candidate = deepcopy(self.current)
        self.candidate["model"]["hyperparameters"]["C"] = 0.1

    @staticmethod
    def comparison(current_f1, candidate_f1):
        return {
            "baseline_metrics": {"f1_macro": current_f1},
            "candidate_metrics": {"f1_macro": candidate_f1},
        }

    def test_better_candidate_is_accepted(self):
        result = select_better_pipeline(
            self.current, self.candidate, self.comparison(0.80, 0.85)
        )
        self.assertTrue(result["accepted"])
        self.assertEqual(result["pipeline"], self.candidate)
        self.assertAlmostEqual(result["f1_macro_gain"], 0.05)

    def test_worse_candidate_is_rejected(self):
        result = select_better_pipeline(
            self.current, self.candidate, self.comparison(0.85, 0.80)
        )
        self.assertFalse(result["accepted"])
        self.assertEqual(result["pipeline"], self.current)

    def test_tie_keeps_current_pipeline(self):
        result = select_better_pipeline(
            self.current, self.candidate, self.comparison(0.85, 0.85)
        )
        self.assertFalse(result["accepted"])
        self.assertEqual(result["pipeline"], self.current)

    def test_invalid_score_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Macro F1 scores"):
            select_better_pipeline(
                self.current,
                self.candidate,
                self.comparison(0.80, float("nan")),
            )

    def test_selected_pipeline_is_a_separate_copy(self):
        result = select_better_pipeline(
            self.current, self.candidate, self.comparison(0.80, 0.85)
        )
        result["pipeline"]["model"]["hyperparameters"]["C"] = 2.0
        self.assertEqual(
            self.candidate["model"]["hyperparameters"]["C"], 0.1
        )


if __name__ == "__main__":
    unittest.main()
