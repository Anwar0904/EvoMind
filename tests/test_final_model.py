import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer

from backend.evaluation.final import evaluate_final_classification_with_model
from backend.evaluation.metrics import evaluate_classification
from backend.evaluation.test_partition import reserve_classification_test_set
from backend.ml.prediction import predict_classification_pipeline
from backend.ml.training import train_classification_pipeline
from backend.models.storage import LocalModelStore


ROOT = Path(__file__).resolve().parents[1]


class FinalModelTests(unittest.TestCase):
    def setUp(self):
        dataset = load_breast_cancer(as_frame=True)
        self.partition = reserve_classification_test_set(
            dataset.data, dataset.target, test_fraction=0.2, random_seed=42
        )
        self.specification = json.loads(
            (ROOT / "contracts/examples/pipeline.v1.json").read_text()
        )
        self.columns = dataset.data.columns.tolist()

    def evaluate(self):
        return evaluate_final_classification_with_model(
            self.specification,
            self.partition,
            numeric_columns=self.columns,
            categorical_columns=[],
        )

    def score(self, model):
        output = predict_classification_pipeline(
            model, self.partition.X_test
        )
        predictions = pd.Series(
            output["predictions"],
            index=self.partition.y_test.index,
            name="prediction",
        )
        return evaluate_classification(
            self.partition.y_test, predictions
        )

    def test_returned_model_is_exact_instance_used_for_scoring(self):
        with patch(
            "backend.evaluation.final.train_classification_pipeline",
            wraps=train_classification_pipeline,
        ) as train, patch(
            "backend.evaluation.final.predict_classification_pipeline",
            wraps=predict_classification_pipeline,
        ) as predict:
            report, model = self.evaluate()

        train.assert_called_once()
        predict.assert_called_once()
        self.assertIs(predict.call_args.args[0], model)
        self.assertEqual(self.score(model), report["test_metrics"])

    def test_saved_final_model_reproduces_report(self):
        report, model = self.evaluate()
        with tempfile.TemporaryDirectory() as directory:
            model_id = str(uuid4())
            store = LocalModelStore(directory)
            store.save(model, model_id=model_id)
            loaded = LocalModelStore(directory).load_trusted(model_id)

            np.testing.assert_array_equal(
                model.predict(self.partition.X_test),
                loaded.predict(self.partition.X_test),
            )
            self.assertEqual(self.score(loaded), report["test_metrics"])


if __name__ == "__main__":
    unittest.main()
