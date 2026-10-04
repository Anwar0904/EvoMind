from copy import deepcopy
import json
from pathlib import Path
import unittest

from backend.agents.comparison_execution import memory_record_hash
from backend.evolution.generation import build_next_population_with_lineage
from backend.evolution.mutation import generate_offspring
from backend.evolution.search_space import classification_search_space


ROOT = Path(__file__).resolve().parents[1]


class MixedMutationTests(unittest.TestCase):
    def setUp(self):
        reference = json.loads(
            (ROOT / "contracts/examples/pipeline.v1.json").read_text()
        )
        reference["model"]["hyperparameters"]["max_iter"] = 5000
        self.space = classification_search_space(
            reference, forest_random_state=17,
        )
        self.lr, self.forest = self.space["reference_pipelines"]
        self.allowed = {
            memory_record_hash(item) for item in self.space["candidates"]
        }

    def test_both_families_can_generate_a_family_switch(self):
        for parent, count, target in (
            (self.lr, 7, "random_forest"),
            (self.forest, 13, "logistic_regression"),
        ):
            with self.subTest(family=parent["model"]["name"]):
                children = generate_offspring(
                    parent, count=count, random_seed=23,
                    search_space=self.space,
                )
                switched = [
                    item for item in children if item["model"]["name"] == target
                ]
                self.assertEqual(len(switched), 1)
                self.assertEqual(
                    switched[0]["preprocessing"], parent["preprocessing"],
                )
                self.assertTrue(all(
                    memory_record_hash(item) in self.allowed
                    for item in children
                ))
                self.assertEqual(
                    len(children),
                    len({memory_record_hash(item) for item in children}),
                )

    def test_both_retained_parents_precede_children(self):
        report = build_next_population_with_lineage(
            [self.lr, self.forest], offspring_per_parent=2,
            random_seed=17, search_space=self.space,
        )
        self.assertEqual(report["population"][:2], [self.lr, self.forest])
        retained = [
            event for event in report["lineage"]
            if event["operator"] == "retained"
        ]
        self.assertEqual(len(retained), 2)
        self.assertTrue(all(event["status"] == "included" for event in retained))
        self.assertTrue(all(
            memory_record_hash(item) in self.allowed
            for item in report["population"]
        ))

    def test_outside_parent_is_rejected(self):
        parent = deepcopy(self.lr)
        parent["model"]["hyperparameters"]["max_iter"] = 6000
        with self.assertRaisesRegex(ValueError, "outside"):
            generate_offspring(parent, count=2, search_space=self.space)

    def test_inputs_are_independent_and_generation_is_reproducible(self):
        original = deepcopy(self.space)
        first = generate_offspring(
            self.lr, count=7, random_seed=23, search_space=self.space,
        )
        second = generate_offspring(
            self.lr, count=7, random_seed=23, search_space=self.space,
        )
        self.assertEqual(first, second)
        first[0]["model"]["hyperparameters"]["class_weight"] = "changed"
        self.assertEqual(self.space, original)
        self.assertNotEqual(first, second)


    def test_family_switch_records_one_complete_model_replacement(self):
        from backend.evolution.lineage import (
            build_lineage_event, validate_generation_lineage,
        )

        for parent, child in (
            (self.lr, self.forest), (self.forest, self.lr),
        ):
            event = build_lineage_event(
                operator="mutation", parents=[parent], child=child,
                parent_indices=[0], status="included", random_seed=17,
            )
            self.assertEqual(len(event["changes"]), 1)
            change = event["changes"][0]
            self.assertEqual(change["path"], "$.model")
            self.assertEqual(change["before"], parent["model"])
            self.assertEqual(change["after"], child["model"])
            generation = {
                "parents": [parent],
                "candidate_pipelines": [child],
                "lineage": [event],
            }
            validate_generation_lineage(generation)
            altered = deepcopy(generation)
            altered["lineage"][0]["changes"][0]["after"] = parent["model"]
            with self.assertRaises(ValueError):
                validate_generation_lineage(altered)

    def test_mixed_generation_lineage_validates_in_candidate_order(self):
        from backend.evolution.lineage import validate_generation_lineage

        parents = [self.lr, self.forest]
        report = build_next_population_with_lineage(
            parents, offspring_per_parent=2,
            random_seed=17, search_space=self.space,
        )
        generation = {
            "parents": parents,
            "candidate_pipelines": report["population"],
            "lineage": report["lineage"],
        }
        validate_generation_lineage(generation)
        self.assertEqual(
            json.loads(json.dumps(generation, allow_nan=False)), generation,
        )


if __name__ == "__main__":
    unittest.main()
