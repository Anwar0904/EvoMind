import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import NotFittedError

from backend.ml.builder import build_pipeline
from backend.ml.prediction import (
    PredictionInputError,
    predict_classification_pipeline,
)
from backend.ml.training import train_classification_pipeline


EXAMPLE_PATH = (
    Path(__file__).resolve().parents[1]
    / "contracts"
    / "examples"
    / "pipeline.v1.json"
)


class PredictionTests(unittest.TestCase):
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
        self.pipeline = train_classification_pipeline(
            self.specification,
            self.X,
            self.y,
            **self.options,
        )

    def test_prediction_matches_pipeline_output(self):
        result = predict_classification_pipeline(self.pipeline, self.X)

        self.assertEqual(
            result["classes"],
            self.pipeline.named_steps["classifier"].classes_.tolist(),
        )
        self.assertEqual(
            result["predictions"],
            self.pipeline.predict(self.X).tolist(),
        )

        probabilities = np.asarray(result["probabilities"])
        self.assertEqual(probabilities.shape, (6, 2))
        self.assertTrue(np.isfinite(probabilities).all())
        self.assertTrue(
            ((probabilities >= 0) & (probabilities <= 1)).all()
        )
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
        np.testing.assert_allclose(
            probabilities,
            self.pipeline.predict_proba(self.X),
        )

    def test_nullable_batch_and_unseen_category(self):
        X_new = pd.DataFrame({
            "age": pd.Series([pd.NA, pd.NA], dtype="Int64"),
            "city": pd.Series(["NEW_CITY", pd.NA], dtype="string"),
        })

        result = predict_classification_pipeline(self.pipeline, X_new)

        self.assertEqual(len(result["predictions"]), 2)
        self.assertTrue(np.isfinite(result["probabilities"]).all())

    def test_input_is_unchanged(self):
        X_new = pd.DataFrame({
            "age": pd.Series([pd.NA, 40], dtype="Int64"),
            "city": pd.Series(["A", pd.NA], dtype="string"),
        })
        original = X_new.copy(deep=True)

        predict_classification_pipeline(self.pipeline, X_new)

        pd.testing.assert_frame_equal(X_new, original)

    def test_fitted_parameters_are_unchanged(self):
        numeric = self.pipeline.named_steps[
            "preprocessor"
        ].named_transformers_["numeric"]

        imputer = numeric.named_steps["imputer"]
        scaler = numeric.named_steps["scaler"]
        classifier = self.pipeline.named_steps["classifier"]

        medians = imputer.statistics_.copy()
        means = scaler.mean_.copy()
        coefficients = classifier.coef_.copy()
        intercept = classifier.intercept_.copy()

        predict_classification_pipeline(
            self.pipeline,
            pd.DataFrame({
                "age": [1000, 2000],
                "city": ["NEW_CITY", "A"],
            }),
        )

        np.testing.assert_array_equal(imputer.statistics_, medians)
        np.testing.assert_array_equal(scaler.mean_, means)
        np.testing.assert_array_equal(classifier.coef_, coefficients)
        np.testing.assert_array_equal(classifier.intercept_, intercept)

    def test_missing_column_is_rejected(self):
        with self.assertRaises(PredictionInputError) as caught:
            predict_classification_pipeline(
                self.pipeline, self.X.drop(columns="age")
            )

        self.assertTrue(any(
            error["rule"] == "missing_column"
            for error in caught.exception.errors
        ))

    def test_infinite_value_is_rejected(self):
        X_new = self.X.copy()
        X_new["age"] = [np.inf, 25, 30, 40, 45, 50]

        with self.assertRaises(PredictionInputError) as caught:
            predict_classification_pipeline(self.pipeline, X_new)

        self.assertTrue(any(
            error["rule"] == "nonfinite_feature"
            for error in caught.exception.errors
        ))

    def test_unfitted_pipeline_is_rejected(self):
        pipeline = build_pipeline(
            self.specification, **self.options
        )

        with self.assertRaises(NotFittedError):
            predict_classification_pipeline(pipeline, self.X)

    def test_empty_batch_is_rejected(self):
        with self.assertRaises(PredictionInputError) as caught:
            predict_classification_pipeline(
                self.pipeline, self.X.iloc[:0]
            )

        self.assertTrue(any(
            error["rule"] == "empty"
            for error in caught.exception.errors
        ))


if __name__ == "__main__":
    unittest.main()