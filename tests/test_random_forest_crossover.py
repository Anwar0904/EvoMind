import json
import unittest
from copy import deepcopy
from pathlib import Path

from backend.evolution.crossover import generate_crossover
from backend.evolution.generation import build_next_population
from backend.ml.validation import validate_pipeline


ROOT = Path(__file__).resolve().parents[1]


class RandomForestCrossoverTests(unittest.TestCase):
    def setUp(self):
        examples = ROOT / "contracts/examples"
        self.forest = json.loads(
            (examples / "pipeline.random-forest.v1.json").read_text()
        )
        self.logistic = json.loads(
            (examples / "pipeline.v1.json").read_text()
        )

    def test_two_different_settings_produce_two_new_combinations(self):
        other = deepcopy(self.forest)
        other["model"]["hyperparameters"]["n_estimators"] = 200
        other["model"]["hyperparameters"]["max_depth"] = 8
        original = deepcopy((self.forest, other))

        children = generate_crossover(self.forest, other, count=10)
        combinations = {
            (
                child["model"]["hyperparameters"]["n_estimators"],
                child["model"]["hyperparameters"]["max_depth"],
            )
            for child in children
        }

        self.assertEqual(combinations, {(100, 8), (200, None)})
        self.assertEqual(len(children), 2)
        self.assertEqual((self.forest, other), original)
        for child in children:
            self.assertEqual(validate_pipeline(child), [])

    def test_every_setting_is_inherited_from_a_parent(self):
        other = deepcopy(self.forest)
        other["preprocessing"]["numeric"]["scaler"] = "standard"
        other["model"]["hyperparameters"].update({
            "n_estimators": 200,
            "max_depth": 8,
            "min_samples_leaf": 2,
            "max_features": "log2",
            "class_weight": "balanced",
            "random_state": 7,
        })

        children = generate_crossover(self.forest, other, count=200)
        self.assertEqual(len(children), 126)
        self.assertEqual(
            len({json.dumps(child, sort_keys=True) for child in children}),
            126,
        )
        for child in children:
            self.assertEqual(validate_pipeline(child), [])
            for setting, value in child["model"]["hyperparameters"].items():
                self.assertIn(value, (
                    self.forest["model"]["hyperparameters"][setting],
                    other["model"]["hyperparameters"][setting],
                ))
            self.assertIn(
                child["preprocessing"]["numeric"]["scaler"],
                ("none", "standard"),
            )

    def test_same_seed_reproduces_children_and_order(self):
        other = deepcopy(self.forest)
        other["model"]["hyperparameters"].update({
            "n_estimators": 200, "max_depth": 8,
        })
        self.assertEqual(
            generate_crossover(self.forest, other, count=2, random_seed=7),
            generate_crossover(self.forest, other, count=2, random_seed=7),
        )

    def test_mixed_families_produce_no_crossover_children(self):
        self.assertEqual(
            generate_crossover(self.forest, self.logistic, count=2), []
        )
        self.assertEqual(
            generate_crossover(self.logistic, self.forest, count=2), []
        )

    def test_mixed_population_retains_parents_and_adds_mutations(self):
        parents = [self.logistic, self.forest]
        original = deepcopy(parents)
        population = build_next_population(
            parents,
            offspring_per_parent=2,
            crossover_per_pair=2,
            random_seed=42,
        )

        self.assertEqual(len(population), 6)
        self.assertEqual(parents, original)
        for parent in parents:
            self.assertIn(parent, population)
        self.assertEqual(
            {item["model"]["name"] for item in population},
            {"logistic_regression", "random_forest"},
        )
        for item in population:
            self.assertEqual(validate_pipeline(item), [])


if __name__ == "__main__":
    unittest.main()
