import json
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from backend.evolution.generation import build_next_population


EXAMPLE_PATH = (
    Path(__file__).resolve().parents[1]
    / "contracts"
    / "examples"
    / "pipeline.v1.json"
)


class GenerationCrossoverTests(unittest.TestCase):
    def setUp(self):
        self.parent_a = json.loads(EXAMPLE_PATH.read_text())
        self.parent_b = deepcopy(self.parent_a)
        self.parent_b["model"]["hyperparameters"]["C"] = 10.0
        self.parent_b["preprocessing"]["numeric"]["scaler"] = "none"
        self.parents = [self.parent_a, self.parent_b]

    @patch("backend.evolution.generation.generate_offspring", return_value=[])
    def test_crossover_children_join_population(self, mutation):
        population = build_next_population(
            self.parents,
            offspring_per_parent=1,
            crossover_per_pair=2,
        )

        combinations = {
            (
                pipeline["model"]["hyperparameters"]["C"],
                pipeline["preprocessing"]["numeric"]["scaler"],
            )
            for pipeline in population
        }
        self.assertEqual(
            combinations,
            {
                (1.0, "standard"),
                (10.0, "none"),
                (1.0, "none"),
                (10.0, "standard"),
            },
        )
        self.assertEqual(len(population), 4)

    @patch("backend.evolution.generation.generate_offspring")
    def test_mutation_and_crossover_duplicates_appear_once(self, mutation):
        child = deepcopy(self.parent_a)
        child["model"]["hyperparameters"]["C"] = 10.0
        mutation.return_value = [child]

        population = build_next_population(
            self.parents,
            offspring_per_parent=1,
            crossover_per_pair=2,
        )

        keys = [json.dumps(p, sort_keys=True) for p in population]
        self.assertEqual(len(keys), 4)
        self.assertEqual(len(keys), len(set(keys)))

    @patch("backend.evolution.generation.generate_crossover")
    @patch("backend.evolution.generation.generate_offspring", return_value=[])
    def test_single_parent_does_not_call_crossover(self, mutation, crossover):
        population = build_next_population(
            [self.parent_a],
            offspring_per_parent=1,
            crossover_per_pair=2,
        )

        self.assertEqual(population, [self.parent_a])
        crossover.assert_not_called()

    @patch("backend.evolution.generation.generate_offspring")
    def test_invalid_crossover_count_stops_generation(self, mutation):
        for count in (-1, True, 1.5, "2"):
            with self.subTest(count=count):
                with self.assertRaises(ValueError):
                    build_next_population(
                        self.parents,
                        offspring_per_parent=1,
                        crossover_per_pair=count,
                    )
        mutation.assert_not_called()

    @patch("backend.evolution.generation.generate_offspring", return_value=[])
    def test_reproducible_population_preserves_parents(self, mutation):
        originals = deepcopy(self.parents)
        options = {
            "offspring_per_parent": 1,
            "crossover_per_pair": 2,
            "random_seed": 7,
        }
        first = build_next_population(self.parents, **options)
        second = build_next_population(self.parents, **options)
        self.assertEqual(first, second)

        first[-1]["model"]["hyperparameters"]["C"] = 99.0
        self.assertEqual(self.parents, originals)
        self.assertNotEqual(first, second)


if __name__ == "__main__":
    unittest.main()
