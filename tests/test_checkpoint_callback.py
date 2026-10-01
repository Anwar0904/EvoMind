import json
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from backend.evolution.search import run_population_search


EXAMPLE_PATH = (
    Path(__file__).resolve().parents[1]
    / "contracts"
    / "examples"
    / "pipeline.v1.json"
)


class CheckpointCallbackTests(unittest.TestCase):
    def setUp(self):
        self.parent = json.loads(EXAMPLE_PATH.read_text())
        self.X = pd.DataFrame({"value": [0.0, 1.0, 2.0, 3.0]})
        self.y = pd.Series([0, 1, 0, 1])
        self.options = {
            "offspring_per_parent": 1,
            "survivor_count": 1,
            "max_generations": 2,
            "numeric_columns": ["value"],
            "categorical_columns": [],
            "validation_fraction": 0.5,
            "random_seed": 42,
            "timeout_seconds": 5,
        }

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

    def search(self, callback):
        return run_population_search(
            [self.parent],
            self.X,
            self.y,
            on_checkpoint=callback,
            **self.options,
        )

    def test_each_completed_generation_produces_checkpoint(self):
        snapshots = []
        with patch(
            "backend.evolution.search.evaluate_population",
            side_effect=self.evaluate,
        ):
            result = self.search(snapshots.append)

        self.assertEqual(len(snapshots), 2)
        for number, snapshot in enumerate(snapshots, start=1):
            self.assertEqual(snapshot["completed_generations"], number)
            self.assertEqual(len(snapshot["history"]), number)
            self.assertEqual(
                snapshot["next_parents"],
                [
                    entry["pipeline"]
                    for entry in snapshot["survivors"]
                ],
            )
            self.assertEqual(
                snapshot["total_evaluations"],
                snapshot["history"][-1]["total_evaluations"],
            )
            self.assertEqual(
                len(snapshot["measured"]) + len(snapshot["failed"]),
                snapshot["total_evaluations"],
            )

        self.assertEqual(snapshots[-1]["history"], result["history"])
        snapshots[0]["history"].clear()
        self.assertEqual(len(snapshots[1]["history"]), 2)

    def test_callback_cannot_modify_search_state(self):
        def damage(snapshot):
            snapshot["history"].clear()
            snapshot["measured"].clear()
            snapshot["next_parents"][0]["model"]["hyperparameters"]["C"] = 999
            snapshot["survivors"].clear()

        with patch(
            "backend.evolution.search.evaluate_population",
            side_effect=self.evaluate,
        ):
            result = self.search(damage)

        self.assertEqual(len(result["history"]), 2)
        self.assertEqual(result["best_pipeline"], self.parent)
        self.assertEqual(result["survivors"][0]["pipeline"], self.parent)

    def test_checkpoint_failure_stops_search(self):
        def unavailable(snapshot):
            raise OSError("Checkpoint storage unavailable")

        with patch(
            "backend.evolution.search.evaluate_population",
            side_effect=self.evaluate,
        ) as evaluate:
            with self.assertRaisesRegex(OSError, "storage unavailable"):
                self.search(unavailable)

        self.assertEqual(evaluate.call_count, 1)

    def test_later_failure_leaves_first_checkpoint_available(self):
        snapshots = []
        calls = 0

        def interrupted(pipelines, *args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("Later evaluation interrupted")
            return self.evaluate(pipelines, *args, **kwargs)

        with patch(
            "backend.evolution.search.evaluate_population",
            side_effect=interrupted,
        ):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                self.search(snapshots.append)

        self.assertEqual(len(snapshots), 1)
        self.assertEqual(snapshots[0]["completed_generations"], 1)

    def test_invalid_callback_starts_no_generation(self):
        with patch(
            "backend.evolution.search.build_next_population"
        ) as build:
            for invalid in (False, 1, "save"):
                with self.subTest(callback=invalid):
                    with self.assertRaises(ValueError):
                        self.search(invalid)

        build.assert_not_called()


if __name__ == "__main__":
    unittest.main()
