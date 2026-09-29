import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd
from sklearn.datasets import make_classification

from backend.core.policy import ResourcePolicy
from backend.experiments.resolution import (
    DatasetInputs,
    EvaluationConfig,
    PipelineConfig,
)
from backend.experiments.runner import run_local_classification_request
from backend.experiments.storage import LocalExperimentStore


ROOT = Path(__file__).resolve().parents[1]


class LocalExperimentRunnerTests(unittest.TestCase):
    def setUp(self):
        self.request = json.loads(
            (ROOT / "contracts/examples/experiment-request.v1.json").read_text(
                encoding="utf-8"
            )
        )
        specification = json.loads(
            (ROOT / "contracts/examples/pipeline.v1.json").read_text(
                encoding="utf-8"
            )
        )
        values, labels = make_classification(
            n_samples=80,
            n_features=4,
            n_informative=3,
            n_redundant=0,
            random_state=7,
        )
        self.resolver = Mock()
        self.resolver.get_dataset.return_value = DatasetInputs(
            version_id=self.request["dataset_version_id"],
            X=pd.DataFrame(values, columns=["a", "b", "c", "d"]),
            y=pd.Series(labels, name="target"),
            numeric_columns=["a", "b", "c", "d"],
            categorical_columns=[],
        )
        self.resolver.get_pipeline.return_value = PipelineConfig(
            version_id=self.request["pipeline_version_id"],
            specification=specification,
        )
        self.resolver.get_evaluation.return_value = EvaluationConfig(
            version_id=self.request["evaluation_protocol_id"],
            validation_fraction=0.25,
        )

    def test_run_saves_real_validation_result(self):
        with tempfile.TemporaryDirectory() as directory:
            store = LocalExperimentStore(directory)
            result = run_local_classification_request(
                self.request,
                self.resolver,
                store,
                ResourcePolicy(),
            )

            self.assertEqual(result["status"], "completed")
            self.assertEqual(result["experiment_id"], self.request["experiment_id"])
            self.assertGreaterEqual(result["validation_metrics"]["f1_macro"], 0)
            self.assertEqual(store.load(self.request["experiment_id"]), result)

    def test_timeout_is_saved_as_failed_result(self):
        with tempfile.TemporaryDirectory() as directory:
            store = LocalExperimentStore(directory)
            with patch(
                "backend.experiments.worker.evaluate_with_timeout",
                side_effect=TimeoutError("deadline reached"),
            ):
                result = run_local_classification_request(
                    self.request,
                    self.resolver,
                    store,
                    ResourcePolicy(),
                )

            self.assertEqual(result["status"], "failed")
            self.assertEqual(result["error"]["code"], "TIMEOUT_EXCEEDED")
            self.assertEqual(store.load(self.request["experiment_id"]), result)

    def test_training_failure_is_saved_as_failed_result(self):
        self.resolver.get_pipeline.return_value.specification = {
            "unsupported": True
        }
        with tempfile.TemporaryDirectory() as directory:
            store = LocalExperimentStore(directory)
            result = run_local_classification_request(
                self.request,
                self.resolver,
                store,
                ResourcePolicy(),
            )

            self.assertEqual(result["status"], "failed")
            self.assertIsNone(result["validation_metrics"])
            self.assertEqual(result["error"]["code"], "EXECUTION_FAILED")
            self.assertEqual(store.load(self.request["experiment_id"]), result)

    def test_rejected_resource_request_does_not_resolve_data(self):
        self.request["resource_limits"]["memory_limit_mb"] = 99999
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "Rejected experiment"):
                run_local_classification_request(
                    self.request,
                    self.resolver,
                    LocalExperimentStore(directory),
                    ResourcePolicy(),
                )
        self.resolver.get_dataset.assert_not_called()


if __name__ == "__main__":
    unittest.main()
