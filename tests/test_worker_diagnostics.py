import json
import unittest
import warnings
from pathlib import Path
from unittest.mock import Mock, patch

from sklearn.datasets import load_breast_cancer
from sklearn.exceptions import ConvergenceWarning

from backend.experiments.worker import (
    _evaluate_child,
    evaluate_with_diagnostics,
)


EXAMPLE_PATH = (
    Path(__file__).resolve().parents[1]
    / "contracts"
    / "examples"
    / "pipeline.v1.json"
)


class WorkerDiagnosticsTests(unittest.TestCase):
    def test_real_training_warning_returns_with_metrics(self):
        pipeline = json.loads(EXAMPLE_PATH.read_text(encoding="utf-8"))
        pipeline["model"]["hyperparameters"]["max_iter"] = 1
        dataset = load_breast_cancer(as_frame=True)

        result = evaluate_with_diagnostics(
            pipeline,
            dataset.data,
            dataset.target,
            numeric_columns=dataset.data.columns.tolist(),
            categorical_columns=[],
            validation_fraction=0.2,
            random_seed=42,
            timeout_seconds=30,
        )

        self.assertEqual(set(result["metrics"]), {"accuracy", "f1_macro"})
        self.assertTrue(any(
            item["category"] == "ConvergenceWarning"
            for item in result["warnings"]
        ))

    @patch("backend.experiments.worker.split_classification_data")
    @patch("backend.experiments.worker.evaluate_classification_candidate")
    def test_warning_details_are_bounded(self, evaluate, split):
        metrics = {"accuracy": 0.8, "f1_macro": 0.8}

        def warn_and_return(*args, **kwargs):
            for index in range(5):
                warnings.warn(
                    str(index) + "x" * 1000,
                    ConvergenceWarning,
                )
            return metrics

        evaluate.side_effect = warn_and_return
        connection = Mock()
        _evaluate_child(connection, {}, None, None, [], [], 0.2, 42)

        message = connection.send.call_args.args[0]
        self.assertEqual(message["status"], "completed")
        self.assertEqual(message["metrics"], metrics)
        self.assertEqual(len(message["warnings"]), 3)
        self.assertTrue(all(
            len(item["message"]) <= 500 for item in message["warnings"]
        ))
        connection.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
