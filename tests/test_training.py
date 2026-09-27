import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from backend.ml.training import (
    TrainingInputError,
    train_classification_pipeline,
)


EXAMPLE_PATH = (
    Path(__file__).resolve().parents[1]
    / "contracts"
    / "examples"
    / "pipeline.v1.json"
)


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.specification = json.loads(
            EXAMPLE_PATH.read_text(encoding="utf-8")
        )
        self.X = pd.DataFrame({
            "age": [20, 25, 30, 40, 45, 50],
            "city": ["A", "B", "A", "B", "A", "B"],
        })
        self.y = pd.Series(
            [0, 0, 0, 1, 1, 1], name="outcome"
        )
        self.options = {
            "numeric_columns": ["age"],
            "categorical_columns": ["city"],
        }

    def train(self, X=None, y=None):
        return train_classification_pipeline(
            self.specification,
            self.X if X is None else X,
            self.y if y is None else y,
            **self.options,
        )

    def test_returns_fitted_pipeline(self):
        pipeline = self.train()
        predictions = pipeline.predict(self.X)

        self.assertEqual(predictions.shape, (6,))
        np.testing.assert_array_equal(
            pipeline.named_steps["classifier"].classes_,
            [0, 1],
        )

    def test_original_data_is_unchanged(self):
        X_before = self.X.copy(deep=True)
        y_before = self.y.copy(deep=True)

        self.train()

        pd.testing.assert_frame_equal(self.X, X_before)
        pd.testing.assert_series_equal(self.y, y_before)

    def test_misaligned_labels_block_builder(self):
        with patch("backend.ml.training.build_pipeline") as builder:
            with self.assertRaises(TrainingInputError) as caught:
                self.train(y=self.y.iloc[::-1])

            builder.assert_not_called()

        self.assertTrue(any(
            error["rule"] == "alignment"
            for error in caught.exception.errors
        ))

    def test_empty_training_feature_blocks_builder(self):
        X = self.X.copy()
        X["age"] = np.nan

        with patch("backend.ml.training.build_pipeline") as builder:
            with self.assertRaises(TrainingInputError) as caught:
                self.train(X=X)

            builder.assert_not_called()

        self.assertTrue(any(
            error["rule"] == "empty_feature"
            for error in caught.exception.errors
        ))

    def test_missing_target_blocks_builder(self):
        y = pd.Series(
            [0, 0, np.nan, 1, 1, 1], name="outcome"
        )

        with patch("backend.ml.training.build_pipeline") as builder:
            with self.assertRaises(TrainingInputError):
                self.train(y=y)

            builder.assert_not_called()

    def test_nullable_features_can_be_fitted(self):
        X = pd.DataFrame({
            "age": pd.Series(
                [20, pd.NA, 30, 40, 45, 50],
                dtype="Int64",
            ),
            "city": pd.Series(
                ["A", "B", pd.NA, "B", "A", "B"],
                dtype="string",
            ),
        })
        original = X.copy(deep=True)

        pipeline = self.train(X=X)

        self.assertTrue(
            hasattr(pipeline.named_steps["classifier"], "coef_")
        )
        pd.testing.assert_frame_equal(X, original)

    def test_invalid_recipe_is_rejected(self):
        self.specification["model"]["hyperparameters"]["C"] = -1

        with self.assertRaises(ValueError):
            self.train()


if __name__ == "__main__":
    unittest.main()