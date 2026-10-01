import json
import unittest
from pathlib import Path

import pandas as pd
from sklearn.datasets import make_classification

from backend.evaluation.splitting import split_classification_data
from backend.experiments.runner import (
    compare_classification_candidates,
    evaluate_classification_candidate,
)


EXAMPLE_PATH = (
    Path(__file__).resolve().parents[1]
    / "contracts"
    / "examples"
    / "pipeline.v1.json"
)


class CandidateRunnerTests(unittest.TestCase):
    def setUp(self):
        values, labels = make_classification(
            n_samples=80,
            n_features=4,
            n_informative=3,
            n_redundant=0,
            random_state=7,
        )
        X = pd.DataFrame(values, columns=["a", "b", "c", "d"])
        y = pd.Series(labels, name="target")
        self.X = X
        self.y = y
        self.split = split_classification_data(
            X, y, validation_fraction=0.25, random_seed=42
        )
        self.specification = json.loads(
            EXAMPLE_PATH.read_text(encoding="utf-8")
        )

    def test_evaluates_candidate_on_validation_split(self):
        metrics = evaluate_classification_candidate(
            self.specification,
            self.split,
            numeric_columns=["a", "b", "c", "d"],
            categorical_columns=[],
        )
        self.assertEqual(set(metrics), {"accuracy", "f1_macro"})
        self.assertTrue(all(0 <= value <= 1 for value in metrics.values()))

    def test_same_candidate_and_split_give_same_metrics(self):
        def evaluate():
            return evaluate_classification_candidate(
                self.specification,
                self.split,
                numeric_columns=["a", "b", "c", "d"],
                categorical_columns=[],
            )

        self.assertEqual(evaluate(), evaluate())

    def test_identical_candidates_have_zero_difference(self):
        result = compare_classification_candidates(
            self.specification,
            self.specification,
            self.X,
            self.y,
            numeric_columns=["a", "b", "c", "d"],
            categorical_columns=[],
            validation_fraction=0.25,
            random_seed=42,
        )
        self.assertEqual(
            result["baseline_metrics"],
            result["candidate_metrics"],
        )
        self.assertEqual(result["f1_macro_delta"], 0.0)

    def test_invalid_pipeline_is_rejected(self):
        invalid = json.loads(json.dumps(self.specification))
        invalid["model"]["name"] = "unsupported_model"

        with self.assertRaisesRegex(ValueError, "Invalid pipeline"):
            evaluate_classification_candidate(
                invalid,
                self.split,
                numeric_columns=["a", "b", "c", "d"],
                categorical_columns=[],
            )


if __name__ == "__main__":
    unittest.main()
