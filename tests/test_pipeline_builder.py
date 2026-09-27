import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from backend.ml.builder import build_pipeline


EXAMPLE_PATH = (
    Path(__file__).resolve().parents[1]
    / "contracts"
    / "examples"
    / "pipeline.v1.json"
)


class PipelineBuilderTests(unittest.TestCase):
    def setUp(self):
        self.specification = json.loads(
            EXAMPLE_PATH.read_text(encoding="utf-8")
        )
        self.X = pd.DataFrame({
            "age": [22, 25, 28, np.nan, 35, 40, 45, 50],
            "income": [25, 30, 35, 40, 55, np.nan, 75, 85],
            "city": ["A", "B", "A", np.nan, "B", "A", "B", "A"],
        })
        self.y = pd.Series([0, 0, 0, 0, 1, 1, 1, 1])

    def build(self):
        return build_pipeline(
            self.specification,
            numeric_columns=["age", "income"],
            categorical_columns=["city"],
        )

    def test_fit_and_predict_with_missing_and_unseen_values(self):
        pipeline = self.build()
        pipeline.fit(self.X, self.y)

        new_rows = pd.DataFrame({
            "age": [26, np.nan, 48],
            "income": [32, 60, 80],
            "city": ["A", "NEW_CITY", np.nan],
        })

        predictions = pipeline.predict(new_rows)
        probabilities = pipeline.predict_proba(new_rows)

        self.assertEqual(predictions.shape, (3,))
        self.assertTrue(set(predictions).issubset({0, 1}))
        self.assertEqual(probabilities.shape, (3, 2))
        self.assertTrue(np.isfinite(probabilities).all())
        self.assertTrue(
            ((probabilities >= 0) & (probabilities <= 1)).all()
        )
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)

    def test_prediction_does_not_refit_preprocessing(self):
        pipeline = self.build()
        pipeline.fit(self.X, self.y)

        numeric = pipeline.named_steps[
            "preprocessor"
        ].named_transformers_["numeric"]

        imputer = numeric.named_steps["imputer"]
        scaler = numeric.named_steps["scaler"]

        np.testing.assert_allclose(imputer.statistics_, [35, 40])

        medians_before = imputer.statistics_.copy()
        means_before = scaler.mean_.copy()

        pipeline.predict(pd.DataFrame({
            "age": [1000],
            "income": [10000],
            "city": ["NEW_CITY"],
        }))

        np.testing.assert_array_equal(
            imputer.statistics_, medians_before
        )
        np.testing.assert_array_equal(scaler.mean_, means_before)

    def test_unselected_column_does_not_affect_predictions(self):
        pipeline = self.build()
        pipeline.fit(self.X, self.y)

        original = pipeline.predict_proba(self.X)
        with_extra = self.X.assign(unselected_column=999999)

        np.testing.assert_allclose(
            original, pipeline.predict_proba(with_extra)
        )

    def test_numeric_only_pipeline(self):
        pipeline = build_pipeline(
            self.specification,
            numeric_columns=["age", "income"],
            categorical_columns=[],
        )
        pipeline.fit(self.X, self.y)
        self.assertEqual(pipeline.predict(self.X).shape, (8,))

    def test_categorical_only_pipeline(self):
        pipeline = build_pipeline(
            self.specification,
            numeric_columns=[],
            categorical_columns=["city"],
        )
        pipeline.fit(self.X, self.y)
        self.assertEqual(pipeline.predict(self.X).shape, (8,))

    def test_duplicate_feature_is_rejected(self):
        with self.assertRaises(ValueError):
            build_pipeline(
                self.specification,
                numeric_columns=["age"],
                categorical_columns=["age"],
            )

    def test_empty_feature_selection_is_rejected(self):
        with self.assertRaises(ValueError):
            build_pipeline(
                self.specification,
                numeric_columns=[],
                categorical_columns=[],
            )

    def test_invalid_recipe_is_rejected(self):
        self.specification["model"]["hyperparameters"]["C"] = -1

        with self.assertRaises(ValueError):
            self.build()


if __name__ == "__main__":
    unittest.main()