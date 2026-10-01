import json
import unittest
from copy import deepcopy
from pathlib import Path

from backend.evolution.crossover import generate_crossover
from backend.ml.validation import validate_pipeline


EXAMPLE_PATH = (
    Path(__file__).resolve().parents[1]
    / "contracts"
    / "examples"
    / "pipeline.v1.json"
)


class CrossoverTests(unittest.TestCase):
    def setUp(self):
        self.parent_a = json.loads(EXAMPLE_PATH.read_text())
        self.parent_b = deepcopy(self.parent_a)
        self.parent_b["model"]["hyperparameters"]["C"] = 10.0
        self.parent_b["preprocessing"]["numeric"]["scaler"] = "none"

    def test_children_combine_parent_settings(self):
        children = generate_crossover(
            self.parent_a, self.parent_b, count=10
        )

        combinations = {
            (
                child["model"]["hyperparameters"]["C"],
                child["preprocessing"]["numeric"]["scaler"],
            )
            for child in children
        }
        self.assertEqual(combinations, {(1.0, "none"), (10.0, "standard")})
        self.assertEqual(len(children), 2)
        for child in children:
            self.assertEqual(validate_pipeline(child), [])

    def test_identical_parents_produce_no_new_children(self):
        self.assertEqual(
            generate_crossover(self.parent_a, self.parent_a, count=3),
            [],
        )

    def test_one_different_setting_produces_no_new_children(self):
        parent_b = deepcopy(self.parent_a)
        parent_b["model"]["hyperparameters"]["C"] = 10.0

        self.assertEqual(
            generate_crossover(self.parent_a, parent_b, count=3),
            [],
        )

    def test_same_seed_reproduces_children_and_order(self):
        first = generate_crossover(
            self.parent_a, self.parent_b, count=2, random_seed=7
        )
        second = generate_crossover(
            self.parent_a, self.parent_b, count=2, random_seed=7
        )
        self.assertEqual(first, second)

    def test_children_do_not_modify_parents(self):
        original_a = deepcopy(self.parent_a)
        original_b = deepcopy(self.parent_b)
        children = generate_crossover(
            self.parent_a, self.parent_b, count=2
        )
        children[0]["model"]["hyperparameters"]["C"] = 99.0

        self.assertEqual(self.parent_a, original_a)
        self.assertEqual(self.parent_b, original_b)
        self.assertNotEqual(children[1]["model"]["hyperparameters"]["C"], 99.0)

    def test_invalid_parent_is_rejected(self):
        for parents in (
            ({}, self.parent_b),
            (self.parent_a, {}),
        ):
            with self.subTest(parents=parents):
                with self.assertRaises(ValueError):
                    generate_crossover(*parents, count=2)

    def test_invalid_count_is_rejected(self):
        for count in (0, -1, True, 1.5, "2"):
            with self.subTest(count=count):
                with self.assertRaises(ValueError):
                    generate_crossover(
                        self.parent_a, self.parent_b, count=count
                    )

    def test_invalid_seed_is_rejected(self):
        for seed in (True, 1.5, "7"):
            with self.subTest(seed=seed):
                with self.assertRaises(ValueError):
                    generate_crossover(
                        self.parent_a,
                        self.parent_b,
                        count=2,
                        random_seed=seed,
                    )


if __name__ == "__main__":
    unittest.main()
