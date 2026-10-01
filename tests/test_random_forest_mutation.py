import json
import unittest
from copy import deepcopy
from pathlib import Path

from backend.evolution.mutation import generate_offspring
from backend.ml.validation import validate_pipeline


ROOT = Path(__file__).resolve().parents[1]


def differences(before, after):
    if isinstance(before, dict) and isinstance(after, dict):
        return sum(differences(before[key], after[key]) for key in before)
    return int(before != after)


class RandomForestMutationTests(unittest.TestCase):
    def setUp(self):
        self.parent = json.loads(
            (ROOT / "contracts/examples/pipeline.random-forest.v1.json")
            .read_text()
        )

    def test_all_children_are_valid_unique_single_setting_changes(self):
        # This example has 12 alternatives across its six mutable settings.
        children = generate_offspring(self.parent, count=12, random_seed=42)
        keys = {json.dumps(child, sort_keys=True) for child in children}

        self.assertEqual(len(children), 12)
        self.assertEqual(len(keys), 12)
        for child in children:
            with self.subTest(child=child):
                self.assertEqual(validate_pipeline(child), [])
                self.assertEqual(differences(self.parent, child), 1)
                self.assertEqual(child["model"]["name"], "random_forest")
                self.assertEqual(
                    child["model"]["hyperparameters"]["random_state"],
                    self.parent["model"]["hyperparameters"]["random_state"],
                )

    def test_same_seed_reproduces_children_and_order(self):
        first = generate_offspring(self.parent, count=8, random_seed=7)
        second = generate_offspring(self.parent, count=8, random_seed=7)
        self.assertEqual(first, second)

    def test_parent_and_children_do_not_share_mutable_settings(self):
        original = deepcopy(self.parent)
        children = generate_offspring(self.parent, count=2)
        other = deepcopy(children[1])

        children[0]["model"]["hyperparameters"]["n_estimators"] = 999
        self.assertEqual(self.parent, original)
        self.assertEqual(children[1], other)

    def test_count_above_available_mutations_is_rejected(self):
        with self.assertRaises(ValueError):
            generate_offspring(self.parent, count=13)


if __name__ == "__main__":
    unittest.main()
