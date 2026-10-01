import json
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from backend.evolution.generation import (
    build_next_population,
    build_next_population_with_lineage,
)
from backend.evolution.lineage import pipeline_id


ROOT = Path(__file__).resolve().parents[1]


class GenerationLineageTests(unittest.TestCase):
    def setUp(self):
        self.parent = json.loads(
            (ROOT / "contracts/examples/pipeline.v1.json").read_text()
        )

    def test_included_events_match_unique_population(self):
        report = build_next_population_with_lineage(
            [self.parent], offspring_per_parent=3, random_seed=42
        )
        included = [
            event["child_id"] for event in report["lineage"]
            if event["status"] == "included"
        ]
        self.assertEqual(
            included,
            [pipeline_id(item) for item in report["population"]],
        )
        self.assertEqual(len(included), len(set(included)))
        self.assertEqual(
            report["population"],
            build_next_population(
                [self.parent], offspring_per_parent=3, random_seed=42
            ),
        )

    def test_mutations_record_one_change_and_actual_seed(self):
        report = build_next_population_with_lineage(
            [self.parent], offspring_per_parent=3, random_seed=7
        )
        mutations = [
            event for event in report["lineage"]
            if event["operator"] == "mutation"
        ]
        self.assertEqual(len(mutations), 3)
        for event in mutations:
            self.assertEqual(event["parent_ids"], [pipeline_id(self.parent)])
            self.assertEqual(event["parent_indices"], [0])
            self.assertEqual(event["random_seed"], 7)
            self.assertEqual(len(event["changes"]), 1)

    def test_duplicate_origins_are_kept_without_duplicate_population(self):
        second = deepcopy(self.parent)
        second["model"]["hyperparameters"]["C"] = 0.1
        second["preprocessing"]["numeric"]["scaler"] = "none"
        child = deepcopy(self.parent)
        child["model"]["hyperparameters"]["C"] = 0.1

        with patch(
            "backend.evolution.generation.generate_offspring",
            side_effect=[[child], [child]],
        ), patch(
            "backend.evolution.generation.generate_crossover",
            return_value=[child],
        ):
            report = build_next_population_with_lineage(
                [self.parent, second],
                offspring_per_parent=1,
                crossover_per_pair=1,
                random_seed=42,
            )

        origins = [
            event for event in report["lineage"]
            if event["child_id"] == pipeline_id(child)
        ]
        self.assertEqual(
            [event["operator"] for event in origins],
            ["mutation", "mutation", "crossover"],
        )
        self.assertEqual(
            [event["status"] for event in origins],
            ["included", "skipped_duplicate", "skipped_duplicate"],
        )
        self.assertEqual(origins[1]["random_seed"], 43)
        self.assertEqual(origins[2]["parent_indices"], [0, 1])
        self.assertEqual(
            origins[2]["parent_ids"],
            [pipeline_id(self.parent), pipeline_id(second)],
        )
        self.assertEqual(len(report["population"]), 3)

    def test_same_seed_reproduces_population_and_events(self):
        options = {"offspring_per_parent": 3, "random_seed": 42}
        first = build_next_population_with_lineage([self.parent], **options)
        second = build_next_population_with_lineage([self.parent], **options)
        self.assertEqual(first, second)

    def test_inputs_and_returned_population_are_independent(self):
        original = deepcopy(self.parent)
        report = build_next_population_with_lineage(
            [self.parent], offspring_per_parent=1
        )
        report["population"][0]["model"]["hyperparameters"]["C"] = 99
        self.assertEqual(self.parent, original)
        self.assertEqual(
            report["lineage"][0]["child_id"], pipeline_id(original)
        )


if __name__ == "__main__":
    unittest.main()
