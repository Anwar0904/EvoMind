import json
import unittest
from copy import deepcopy
from pathlib import Path

from backend.evolution.mutation import generate_offspring
from backend.ml.validation import validate_pipeline


EXAMPLE_PATH = (
    Path(__file__).resolve().parents[1]
    / "contracts"
    / "examples"
    / "pipeline.v1.json"
)


class MutationTests(unittest.TestCase):
    def setUp(self):
        self.parent = json.loads(EXAMPLE_PATH.read_text(encoding="utf-8"))

    def test_children_are_valid_distinct_and_different_from_parent(self):
        children = generate_offspring(self.parent, count=6, random_seed=42)

        self.assertEqual(len(children), 6)
        fingerprints = {json.dumps(child, sort_keys=True) for child in children}
        self.assertEqual(len(fingerprints), 6)
        for child in children:
            self.assertEqual(validate_pipeline(child), [])
            self.assertNotEqual(child, self.parent)

    def test_each_child_changes_only_one_allowed_setting(self):
        original = deepcopy(self.parent)
        paths = (
            ("model", "hyperparameters", "C"),
            ("preprocessing", "numeric", "scaler"),
            ("model", "hyperparameters", "class_weight"),
        )
        children = generate_offspring(self.parent, count=6)
        for child in children:
            restored = deepcopy(child)
            changes = 0
            for section, group, setting in paths:
                old = original[section][group][setting]
                if child[section][group][setting] != old:
                    changes += 1
                restored[section][group][setting] = old
            self.assertEqual(changes, 1)
            self.assertEqual(restored, original)

        children[0]["model"]["hyperparameters"]["C"] = 999.0
        self.assertEqual(self.parent, original)

    def test_same_seed_reproduces_children_and_order(self):
        first = generate_offspring(self.parent, count=4, random_seed=17)
        second = generate_offspring(self.parent, count=4, random_seed=17)
        self.assertEqual(first, second)

    def test_invalid_count_is_rejected(self):
        for count in (0, -1, True, 1.5, 100):
            with self.subTest(count=count):
                with self.assertRaises(ValueError):
                    generate_offspring(self.parent, count=count)

    def test_invalid_parent_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "parent pipeline is invalid"):
            generate_offspring({}, count=1)


if __name__ == "__main__":
    unittest.main()
