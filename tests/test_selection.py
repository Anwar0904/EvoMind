import json
import unittest
from pathlib import Path

from backend.evolution.selection import select_survivors


EXAMPLE_PATH = (
    Path(__file__).resolve().parents[1]
    / "contracts"
    / "examples"
    / "pipeline.v1.json"
)


class SurvivorSelectionTests(unittest.TestCase):
    def entry(self, c, score, converged=True):
        pipeline = json.loads(EXAMPLE_PATH.read_text(encoding="utf-8"))
        pipeline["model"]["hyperparameters"]["C"] = c
        return {
            "pipeline": pipeline,
            "metrics": {"accuracy": score, "f1_macro": score},
            "converged": converged,
            "warnings": [],
        }

    def test_best_converged_candidates_survive(self):
        population = {"ranked": [
            self.entry(10.0, 0.99, converged=False),
            self.entry(1.0, 0.80),
            self.entry(0.1, 0.85),
        ]}
        survivors = select_survivors(population, count=2)

        self.assertEqual(
            [item["pipeline"]["model"]["hyperparameters"]["C"]
             for item in survivors],
            [0.1, 1.0],
        )

    def test_no_converged_candidate_stops_selection(self):
        population = {"ranked": [self.entry(1.0, 0.99, converged=False)]}
        with self.assertRaisesRegex(ValueError, "No converged candidates"):
            select_survivors(population, count=1)

    def test_invalid_survivor_count_is_rejected(self):
        population = {"ranked": [self.entry(1.0, 0.80)]}
        for count in (0, -1, True, 1.5):
            with self.subTest(count=count):
                with self.assertRaises(ValueError):
                    select_survivors(population, count=count)

    def test_fewer_eligible_candidates_returns_available_ones(self):
        population = {"ranked": [self.entry(1.0, 0.80)]}
        self.assertEqual(len(select_survivors(population, count=3)), 1)

    def test_tie_preserves_input_order(self):
        population = {"ranked": [
            self.entry(1.0, 0.80),
            self.entry(0.1, 0.80),
        ]}
        survivors = select_survivors(population, count=1)
        self.assertEqual(
            survivors[0]["pipeline"]["model"]["hyperparameters"]["C"], 1.0
        )

    def test_selected_records_are_independent_copies(self):
        population = {"ranked": [self.entry(1.0, 0.80)]}
        survivors = select_survivors(population, count=1)
        survivors[0]["pipeline"]["model"]["hyperparameters"]["C"] = 99.0

        self.assertEqual(
            population["ranked"][0]["pipeline"]["model"]["hyperparameters"]["C"],
            1.0,
        )


if __name__ == "__main__":
    unittest.main()
