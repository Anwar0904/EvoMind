import json
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import pandas as pd

from backend.evolution.checkpoints import (
    build_search_checkpoint,
    validate_search_checkpoint,
)
from backend.evolution.search import run_population_search


EXAMPLE_PATH = (
    Path(__file__).resolve().parents[1]
    / "contracts"
    / "examples"
    / "pipeline.v1.json"
)


class SearchCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.parent = json.loads(EXAMPLE_PATH.read_text())
        self.search_id = str(uuid4())
        self.snapshots = []
        self.configuration = {
            "random_seed": 42,
            "max_generations": 2,
            "offspring_per_parent": 1,
        }
        with patch(
            "backend.evolution.search.evaluate_population",
            side_effect=self.evaluate,
        ):
            self.run_search(self.snapshots.append)
        self.record = self.build(self.snapshots[-1])

    def evaluate(self, pipelines, *args, **kwargs):
        return {
            "ranked": [
                {
                    "pipeline": deepcopy(pipeline),
                    "metrics": {"accuracy": 0.8, "f1_macro": 0.8},
                    "converged": True,
                    "warnings": [],
                }
                for pipeline in pipelines
            ],
            "failures": [],
        }

    def run_search(self, callback, max_generations=2):
        return run_population_search(
            [self.parent],
            pd.DataFrame({"value": [0.0, 1.0, 2.0, 3.0]}),
            pd.Series([0, 1, 0, 1]),
            offspring_per_parent=1,
            survivor_count=1,
            max_generations=max_generations,
            numeric_columns=["value"],
            categorical_columns=[],
            validation_fraction=0.5,
            random_seed=42,
            timeout_seconds=5,
            on_checkpoint=callback,
        )

    def build(self, state):
        return build_search_checkpoint(
            state,
            search_id=self.search_id,
            dataset_version_id="development-dataset-v1",
            evaluation_protocol_id="holdout-v1",
            configuration=self.configuration,
        )

    def test_every_completed_generation_builds_valid_checkpoint(self):
        records = [self.build(state) for state in self.snapshots]
        for record in records:
            validate_search_checkpoint(record)
        self.assertNotEqual(
            records[0]["checkpoint_id"], records[1]["checkpoint_id"]
        )
        self.assertEqual(
            self.build(self.snapshots[0])["checkpoint_id"],
            records[0]["checkpoint_id"],
        )

    def test_record_does_not_share_mutable_inputs(self):
        original = deepcopy(self.record)
        self.snapshots[-1]["history"].clear()
        self.configuration["random_seed"] = 7
        self.assertEqual(self.record, original)

    def test_inconsistent_state_is_rejected(self):
        for change in (
            "generation_count",
            "total_evaluations",
            "next_parents",
            "generation_parents",
        ):
            record = deepcopy(self.record)
            state = record["state"]
            if change == "generation_count":
                state["completed_generations"] += 1
            elif change == "total_evaluations":
                state["total_evaluations"] += 1
            elif change == "next_parents":
                state["next_parents"][0]["model"]["hyperparameters"]["C"] = 99
            else:
                state["history"][1]["parents"][0]["model"]["hyperparameters"]["C"] = 99
            with self.subTest(change=change):
                with self.assertRaises(ValueError):
                    validate_search_checkpoint(record)

    def test_missing_duplicate_or_changed_cache_is_rejected(self):
        for change in ("missing", "duplicate", "changed"):
            record = deepcopy(self.record)
            cache = record["state"]["measured"]
            if change == "missing":
                cache.pop()
            elif change == "duplicate":
                cache.append(deepcopy(cache[0]))
            else:
                cache[0]["metrics"]["f1_macro"] = 0.2
            with self.subTest(change=change):
                with self.assertRaises(ValueError):
                    validate_search_checkpoint(record)

    def test_invalid_identity_timestamp_and_nonfinite_value_are_rejected(self):
        for field, value in (
            ("checkpoint_id", str(uuid4())),
            ("search_id", "not-a-uuid"),
            ("created_at", "2026-10-01T12:00:00"),
        ):
            record = deepcopy(self.record)
            record[field] = value
            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    validate_search_checkpoint(record)

        record = deepcopy(self.record)
        record["state"]["duration_seconds"] = float("nan")
        with self.assertRaises(ValueError):
            validate_search_checkpoint(record)

    def test_changed_lineage_is_rejected(self):
        record = deepcopy(self.record)
        record["state"]["history"][0]["lineage"][1]["child_id"] = "0" * 64
        with self.assertRaises(ValueError):
            validate_search_checkpoint(record)

    def test_failed_evaluation_is_preserved_in_checkpoint_cache(self):
        snapshots = []

        def evaluate_with_failure(pipelines, *args, **kwargs):
            report = self.evaluate(pipelines)
            failed = report["ranked"].pop()
            report["failures"].append({
                "pipeline": failed["pipeline"],
                "error": "Experiment worker exceeded its time limit.",
            })
            return report

        with patch(
            "backend.evolution.search.evaluate_population",
            side_effect=evaluate_with_failure,
        ):
            self.run_search(snapshots.append, max_generations=1)

        record = self.build(snapshots[0])
        validate_search_checkpoint(record)
        self.assertEqual(len(record["state"]["failed"]), 1)
        self.assertEqual(record["state"]["total_evaluations"], 2)


if __name__ == "__main__":
    unittest.main()
