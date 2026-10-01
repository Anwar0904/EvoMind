import json
import unittest
import warnings
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from pandas.testing import assert_frame_equal, assert_series_equal
from sklearn.datasets import load_breast_cancer
from sklearn.exceptions import ConvergenceWarning

from backend.evaluation.final import evaluate_final_classification
from backend.evaluation.test_partition import (
    DevelopmentTestSplit,
    reserve_classification_test_set,
)
from backend.ml.training import train_classification_pipeline


EXAMPLE_PATH = (
    Path(__file__).resolve().parents[1]
    / "contracts"
    / "examples"
    / "pipeline.v1.json"
)


class FinalEvaluationTests(unittest.TestCase):
    def setUp(self):
        dataset = load_breast_cancer(as_frame=True)
        self.partition = reserve_classification_test_set(
            dataset.data, dataset.target, random_seed=42
        )
        self.specification = json.loads(EXAMPLE_PATH.read_text())
        self.columns = dataset.data.columns.tolist()

    def evaluate(self, specification=None, partition=None):
        return evaluate_final_classification(
            self.specification if specification is None else specification,
            self.partition if partition is None else partition,
            numeric_columns=self.columns,
            categorical_columns=[],
        )

    def test_returns_real_test_metrics_and_row_counts(self):
        result = self.evaluate()

        self.assertEqual(set(result["test_metrics"]), {"accuracy", "f1_macro"})
        for score in result["test_metrics"].values():
            self.assertTrue(0 <= score <= 1)
        self.assertEqual(result["development_rows"], 455)
        self.assertEqual(result["test_rows"], 114)
        self.assertTrue(result["converged"])

    @patch(
        "backend.evaluation.final.train_classification_pipeline",
        wraps=train_classification_pipeline,
    )
    def test_training_receives_only_development_rows(self, train):
        self.evaluate()
        args = train.call_args.args

        assert_frame_equal(args[1], self.partition.X_development)
        assert_series_equal(args[2], self.partition.y_development)
        self.assertFalse(
            set(args[1].index) & set(self.partition.X_test.index)
        )
        self.assertEqual(train.call_count, 1)

    @patch("backend.evaluation.final.train_classification_pipeline")
    def test_overlapping_rows_are_rejected_before_training(self, train):
        overlap = DevelopmentTestSplit(
            X_development=self.partition.X_development,
            y_development=self.partition.y_development,
            X_test=self.partition.X_development,
            y_test=self.partition.y_development,
        )

        with self.assertRaisesRegex(ValueError, "overlap"):
            self.evaluate(partition=overlap)
        train.assert_not_called()

    @patch("backend.evaluation.final.train_classification_pipeline")
    def test_invalid_pipeline_is_rejected_before_training(self, train):
        with self.assertRaisesRegex(ValueError, "selected pipeline"):
            self.evaluate(specification={})
        train.assert_not_called()

    def test_evaluation_preserves_inputs_and_specification(self):
        original = deepcopy(self.partition)
        specification = deepcopy(self.specification)
        self.evaluate()

        assert_frame_equal(
            self.partition.X_development, original.X_development
        )
        assert_frame_equal(self.partition.X_test, original.X_test)
        assert_series_equal(
            self.partition.y_development, original.y_development
        )
        assert_series_equal(self.partition.y_test, original.y_test)
        self.assertEqual(self.specification, specification)

    @patch("backend.evaluation.final.train_classification_pipeline")
    def test_convergence_warning_is_attached_to_report(self, train):
        def fit(*args, **kwargs):
            warnings.warn("Did not converge", ConvergenceWarning)
            return train_classification_pipeline(*args, **kwargs)

        train.side_effect = fit
        result = self.evaluate()

        self.assertFalse(result["converged"])
        self.assertTrue(any(
            item["category"] == "ConvergenceWarning"
            for item in result["warnings"]
        ))
        self.assertIn("f1_macro", result["test_metrics"])


if __name__ == "__main__":
    unittest.main()
