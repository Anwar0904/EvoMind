import json
import unittest
from pathlib import Path
from unittest.mock import Mock

import pandas as pd

from backend.experiments.resolution import (
    DatasetInputs,
    EvaluationConfig,
    PipelineConfig,
    resolve_experiment_request,
)


REQUEST_PATH = (
    Path(__file__).resolve().parents[1]
    / "contracts"
    / "examples"
    / "experiment-request.v1.json"
)


class ExperimentResolutionTests(unittest.TestCase):
    def setUp(self):
        self.request = json.loads(REQUEST_PATH.read_text(encoding="utf-8"))
        self.resolver = Mock()
        self.resolver.get_dataset.return_value = DatasetInputs(
            version_id=self.request["dataset_version_id"],
            X=pd.DataFrame({"feature": [1, 2]}),
            y=pd.Series([0, 1]),
            numeric_columns=["feature"],
            categorical_columns=[],
        )
        self.resolver.get_pipeline.return_value = PipelineConfig(
            version_id=self.request["pipeline_version_id"],
            specification={},
        )
        self.resolver.get_evaluation.return_value = EvaluationConfig(
            version_id=self.request["evaluation_protocol_id"],
            validation_fraction=0.2,
        )

    def test_matching_references_are_resolved(self):
        dataset, pipeline, evaluation = resolve_experiment_request(
            self.request, self.resolver
        )
        self.assertEqual(dataset.version_id, self.request["dataset_version_id"])
        self.assertEqual(pipeline.version_id, self.request["pipeline_version_id"])
        self.assertEqual(
            evaluation.version_id, self.request["evaluation_protocol_id"]
        )
        self.resolver.get_dataset.assert_called_once_with(
            self.request["dataset_version_id"]
        )

    def test_mismatched_pipeline_version_is_rejected(self):
        self.resolver.get_pipeline.return_value.version_id = (
            "77777777-7777-4777-8777-777777777777"
        )
        with self.assertRaisesRegex(ValueError, "pipeline version"):
            resolve_experiment_request(self.request, self.resolver)

    def test_invalid_request_does_not_call_resolver(self):
        with self.assertRaisesRegex(ValueError, "Invalid experiment request"):
            resolve_experiment_request({}, self.resolver)
        self.resolver.get_dataset.assert_not_called()


if __name__ == "__main__":
    unittest.main()
