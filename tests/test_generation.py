import json
import unittest
from copy import deepcopy
from pathlib import Path

from backend.evolution.generation import build_next_population
from backend.ml.validation import validate_pipeline


EXAMPLE_PATH = (
    Path(__file__).resolve().parents[1]
    / "contracts"
    / "examples"
    / "pipeline.v1.json"
)


class GenerationTests(unittest.TestCase):
    def setUp(self):
        first = json.loads(EXAMPLE_PATH.read_text(encoding="utf-8"))
        second = deepcopy(first)
        second["model"]["hyperparameters"]["C"] = 0.1
        self.parents = [first, second]

    def test_parents_remain_and_overlapping_children_are_unique(self):
        population = build_next_population(
            self.parents, offspring_per_parent=6, random_seed=42
        )

        for parent in self.parents:
            self.assertIn(parent, population)
        keys = {json.dumps(item, sort_keys=True) for item in population}
        self.assertEqual(len(keys), len(population))
        self.assertEqual(len(population), 9)
        for pipeline in population:
            self.assertEqual(validate_pipeline(pipeline), [])

    def test_same_seed_reproduces_population(self):
        first = build_next_population(
            self.parents, offspring_per_parent=3, random_seed=17
        )
        second = build_next_population(
            self.parents, offspring_per_parent=3, random_seed=17
        )
        self.assertEqual(first, second)

    def test_population_does_not_modify_parent_records(self):
        original = deepcopy(self.parents)
        population = build_next_population(
            self.parents, offspring_per_parent=3
        )
        population[0]["model"]["hyperparameters"]["C"] = 999.0

        self.assertEqual(self.parents, original)

    def test_invalid_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            build_next_population([], offspring_per_parent=1)
        with self.assertRaises(ValueError):
            build_next_population([{}], offspring_per_parent=1)
        with self.assertRaises(ValueError):
            build_next_population(self.parents, offspring_per_parent=0)
        with self.assertRaises(ValueError):
            build_next_population(
                self.parents, offspring_per_parent=1, random_seed=True
            )


if __name__ == "__main__":
    unittest.main()
