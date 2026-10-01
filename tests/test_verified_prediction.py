import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from uuid import uuid4

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

from backend.ml.training import train_classification_pipeline
from backend.models.prediction import predict_verified_classification


ROOT = Path(__file__).resolve().parents[1]


class VerifiedPredictionTests(unittest.TestCase):
    def setUp(self):
        values, labels = make_classification(
            n_samples=60,
            n_features=4,
            n_informative=3,
            n_redundant=0,
            random_state=7,
        )
        self.X = pd.DataFrame(values, columns=["a", "b", "c", "d"])
        specification = json.loads(
            (ROOT / "contracts/examples/pipeline.v1.json").read_text()
        )
        self.model = train_classification_pipeline(
            specification,
            self.X,
            pd.Series(labels),
            numeric_columns=["a", "b", "c", "d"],
            categorical_columns=[],
        )
        self.search_id = str(uuid4())
        self.model_id = str(uuid4())
        self.link = {
            "search_id": self.search_id,
            "model_id": self.model_id,
            "pipeline_sha256": "a" * 64,
            "model_manifest_sha256": "b" * 64,
        }
        self.links = Mock()
        self.links.load.return_value = self.link
        self.models = Mock()
        self.models.load_trusted.return_value = self.model
        self.searches = Mock()
        self.finals = Mock()

        verification = patch(
            "backend.models.prediction.validate_model_link"
        )
        self.verify = verification.start()
        self.addCleanup(verification.stop)

    def predict(self, X=None):
        return predict_verified_classification(
            self.search_id,
            self.X if X is None else X,
            link_store=self.links,
            model_store=self.models,
            search_store=self.searches,
            final_store=self.finals,
        )

    def test_predictions_include_identity_and_use_linked_hash(self):
        original = self.X.copy(deep=True)
        result = self.predict()
        self.assertEqual(result["search_id"], self.search_id)
        self.assertEqual(result["model_id"], self.model_id)
        self.assertEqual(result["pipeline_sha256"], "a" * 64)
        np.testing.assert_array_equal(
            result["result"]["predictions"], self.model.predict(self.X)
        )
        self.models.load_trusted.assert_called_once_with(
            self.model_id,
            expected_manifest_sha256="b" * 64,
        )
        self.verify.assert_called_once_with(
            self.link,
            model_store=self.models,
            search_store=self.searches,
            final_store=self.finals,
        )
        pd.testing.assert_frame_equal(self.X, original)

    def test_missing_link_does_not_load_model(self):
        self.links.load.side_effect = FileNotFoundError("Missing link")
        with self.assertRaises(FileNotFoundError):
            self.predict()
        self.verify.assert_not_called()
        self.models.load_trusted.assert_not_called()

    def test_failed_verification_does_not_load_model(self):
        self.verify.side_effect = ValueError("Changed source")
        with self.assertRaisesRegex(ValueError, "Changed source"):
            self.predict()
        self.models.load_trusted.assert_not_called()

    def test_failed_model_load_does_not_predict(self):
        self.models.load_trusted.side_effect = ValueError("Changed manifest")
        with patch(
            "backend.models.prediction.predict_classification_pipeline"
        ) as predict:
            with self.assertRaisesRegex(ValueError, "Changed manifest"):
                self.predict()
        predict.assert_not_called()

    def test_missing_feature_is_rejected(self):
        with self.assertRaises(ValueError):
            self.predict(self.X.drop(columns=["a"]))


if __name__ == "__main__":
    unittest.main()
