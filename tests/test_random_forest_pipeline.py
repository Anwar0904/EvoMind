import json
import unittest
from copy import deepcopy
from pathlib import Path

import pandas as pd
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from backend.ml.builder import build_pipeline
from backend.ml.prediction import predict_classification_pipeline
from backend.ml.training import train_classification_pipeline
from backend.ml.validation import validate_pipeline


ROOT = Path(__file__).resolve().parents[1]


class RandomForestPipelineTests(unittest.TestCase):
    def setUp(self):
        self.specification = json.loads(
            (ROOT / "contracts/examples/pipeline.random-forest.v1.json")
            .read_text()
        )
        self.specification["model"]["hyperparameters"]["n_estimators"] = 20
        self.specification["model"]["hyperparameters"]["max_depth"] = 4
        values, labels = make_classification(
            n_samples=80, n_features=4, n_informative=3,
            n_redundant=0, random_state=7,
        )
        self.X = pd.DataFrame(values, columns=["a", "b", "c", "d"])
        self.X["group"] = ["first" if i % 2 else "second" for i in range(80)]
        self.X.loc[0, "a"] = float("nan")
        self.X.loc[1, "group"] = None
        self.y = pd.Series(labels, name="target")
        self.columns = {
            "numeric_columns": ["a", "b", "c", "d"],
            "categorical_columns": ["group"],
        }

    def train(self):
        return train_classification_pipeline(
            self.specification, self.X, self.y, **self.columns
        )

    def test_forest_example_is_valid(self):
        self.assertEqual(validate_pipeline(self.specification), [])

    def test_invalid_forest_settings_are_rejected(self):
        for name, value in (
            ("n_estimators", 0), ("n_estimators", 1001),
            ("max_depth", 0), ("max_depth", 65),
            ("min_samples_leaf", 0), ("max_features", "auto"),
            ("random_state", True), ("random_state", -1),
            ("random_state", 2**32), ("class_weight", "unknown"),
        ):
            specification = deepcopy(self.specification)
            specification["model"]["hyperparameters"][name] = value
            with self.subTest(name=name, value=value):
                self.assertTrue(validate_pipeline(specification))
                with self.assertRaises(ValueError):
                    build_pipeline(specification, **self.columns)

    def test_model_parameter_sets_cannot_be_mixed(self):
        specification = deepcopy(self.specification)
        specification["model"]["hyperparameters"]["C"] = 1.0
        self.assertTrue(validate_pipeline(specification))

        specification = deepcopy(self.specification)
        specification["model"]["name"] = "logistic_regression"
        self.assertTrue(validate_pipeline(specification))

        specification = deepcopy(self.specification)
        del specification["model"]["hyperparameters"]["random_state"]
        self.assertTrue(validate_pipeline(specification))

    def test_mixed_features_train_and_predict_without_mutating_inputs(self):
        original_X = self.X.copy(deep=True)
        original_y = self.y.copy(deep=True)
        original_specification = deepcopy(self.specification)
        fitted = self.train()

        classifier = fitted.named_steps["classifier"]
        self.assertIsInstance(classifier, RandomForestClassifier)
        self.assertEqual(classifier.random_state, 42)
        self.assertEqual(classifier.n_jobs, 1)

        new_rows = self.X.iloc[:5].copy()
        new_rows["group"] = "previously_unseen"
        output = predict_classification_pipeline(fitted, new_rows)
        self.assertEqual(len(output["predictions"]), 5)
        self.assertTrue(set(output["predictions"]).issubset({0, 1}))
        json.dumps(output, allow_nan=False)

        pd.testing.assert_frame_equal(self.X, original_X)
        pd.testing.assert_series_equal(self.y, original_y)
        self.assertEqual(self.specification, original_specification)

    def test_same_seed_reproduces_predictions_and_probabilities(self):
        first = predict_classification_pipeline(self.train(), self.X)
        second = predict_classification_pipeline(self.train(), self.X)
        self.assertEqual(first, second)

    def test_existing_logistic_regression_still_builds(self):
        specification = json.loads(
            (ROOT / "contracts/examples/pipeline.v1.json").read_text()
        )
        self.assertEqual(validate_pipeline(specification), [])
        pipeline = build_pipeline(specification, **self.columns)
        self.assertIsInstance(
            pipeline.named_steps["classifier"], LogisticRegression
        )


if __name__ == "__main__":
    unittest.main()
