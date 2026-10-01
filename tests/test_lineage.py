import json
import unittest
from copy import deepcopy
from pathlib import Path

from backend.evolution.lineage import build_lineage_event, pipeline_id


ROOT = Path(__file__).resolve().parents[1]


class LineageTests(unittest.TestCase):
    def setUp(self):
        self.parent = json.loads(
            (ROOT / "contracts/examples/pipeline.v1.json").read_text()
        )

    def event(self, **overrides):
        options = {
            "operator": "retained",
            "parents": [self.parent],
            "child": self.parent,
            "parent_indices": [0],
            "status": "included",
        }
        options.update(overrides)
        return build_lineage_event(**options)

    def test_identity_is_stable_across_dictionary_order(self):
        reordered = dict(reversed(list(self.parent.items())))
        self.assertEqual(pipeline_id(self.parent), pipeline_id(reordered))
        self.assertEqual(len(pipeline_id(self.parent)), 64)
        child = deepcopy(self.parent)
        child["model"]["hyperparameters"]["C"] = 0.1
        self.assertNotEqual(pipeline_id(self.parent), pipeline_id(child))

    def test_mutation_records_exact_setting_change(self):
        child = deepcopy(self.parent)
        old_c = self.parent["model"]["hyperparameters"]["C"]
        new_c = old_c * 2
        child["model"]["hyperparameters"]["C"] = new_c
        event = self.event(
            operator="mutation", child=child, random_seed=42
        )
        self.assertEqual(event["parent_ids"], [pipeline_id(self.parent)])
        self.assertEqual(event["child_id"], pipeline_id(child))
        self.assertEqual(event["random_seed"], 42)
        self.assertEqual(event["changes"], [{
            "parent_id": pipeline_id(self.parent),
            "path": "$.model.hyperparameters.C",
            "before": old_c,
            "after": new_c,
        }])

    def test_crossover_records_both_parents(self):
        second = deepcopy(self.parent)
        second["model"]["hyperparameters"]["C"] = 0.1
        second["preprocessing"]["numeric"]["scaler"] = "none"
        child = deepcopy(self.parent)
        child["model"]["hyperparameters"]["C"] = 0.1
        event = self.event(
            operator="crossover",
            parents=[self.parent, second],
            parent_indices=[0, 1],
            child=child,
            status="skipped_duplicate",
            random_seed=7,
        )
        self.assertEqual(
            event["parent_ids"],
            [pipeline_id(self.parent), pipeline_id(second)],
        )
        self.assertEqual(event["parent_indices"], [0, 1])
        self.assertEqual(len(event["changes"]), 2)
        self.assertEqual(event["status"], "skipped_duplicate")

    def test_retained_parent_has_no_changes(self):
        event = self.event()
        self.assertEqual(event["changes"], [])
        self.assertEqual(event["child_id"], event["parent_ids"][0])

    def test_inputs_are_not_modified_or_shared(self):
        original = deepcopy(self.parent)
        indices = [0]
        event = self.event(parent_indices=indices)
        event["parent_indices"].append(3)
        self.assertEqual(indices, [0])
        self.assertEqual(self.parent, original)

    def test_invalid_inputs_are_rejected(self):
        for overrides in (
            {"operator": "unknown"},
            {"parents": []},
            {"child": {}},
            {"parent_indices": [True]},
            {"status": "accepted"},
            {"random_seed": True},
        ):
            with self.subTest(overrides=overrides):
                with self.assertRaises(ValueError):
                    self.event(**overrides)


if __name__ == "__main__":
    unittest.main()
