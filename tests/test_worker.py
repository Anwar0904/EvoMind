import json
import unittest
from pathlib import Path

import pandas as pd
from sklearn.datasets import make_classification

from backend.experiments.worker import evaluate_with_timeout


EXAMPLE_PATH = (
    Path(__file__).resolve().parents[1]
    / "contracts"
    / "examples"
    / "pipeline.v1.json"
)


class ExperimentWorkerTests(unittest.TestCase):
    def setUp(self):
        values, labels = make_classification(
            n_samples=80,
            n_features=4,
            n_informative=3,
            n_redundant=0,
            random_state=7,
        )
        self.X = pd.DataFrame(values, columns=["a", "b", "c", "d"])
        self.y = pd.Series(labels, name="target")
        self.specification = json.loads(
            EXAMPLE_PATH.read_text(encoding="utf-8")
        )

    def evaluate(self, timeout_seconds):
        return evaluate_with_timeout(
            self.specification,
            self.X,
            self.y,
            numeric_columns=["a", "b", "c", "d"],
            categorical_columns=[],
            validation_fraction=0.25,
            random_seed=42,
            timeout_seconds=timeout_seconds,
        )

    def test_child_returns_real_metrics(self):
        metrics = self.evaluate(timeout_seconds=30)
        self.assertEqual(set(metrics), {"accuracy", "f1_macro"})
        self.assertTrue(all(0 <= value <= 1 for value in metrics.values()))

    def test_deadline_stops_child_process(self):
        with self.assertRaises(TimeoutError):
            self.evaluate(timeout_seconds=0.001)


if __name__ == "__main__":
    unittest.main()
