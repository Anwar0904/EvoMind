import unittest
from copy import deepcopy

import pandas as pd

import test_search_checkpoints as checkpoint_fixtures

from backend.evolution.checkpoints import build_search_checkpoint
from backend.evolution.resume import prepare_search_resume
from backend.ml.fingerprints import fingerprint_classification_data


class ResumeInputTests(unittest.TestCase):
    def setUp(self):
        fixture = checkpoint_fixtures.SearchCheckpointTests(
            "test_every_completed_generation_builds_valid_checkpoint"
        )
        fixture.setUp()
        self.parent = deepcopy(fixture.parent)
        self.X = pd.DataFrame({"value": [0.0, 1.0, 2.0, 3.0]})
        self.y = pd.Series([0, 1, 0, 1])
        self.configuration = {
            "offspring_per_parent": 1,
            "survivor_count": 1,
            "max_generations": 2,
            "numeric_columns": ["value"],
            "categorical_columns": [],
            "validation_fraction": 0.5,
            "random_seed": 42,
            "timeout_seconds": 5,
        }
        saved_configuration = {
            **self.configuration,
            "data_fingerprints": {
                "development": fingerprint_classification_data(self.X, self.y)
            },
        }
        self.checkpoint = build_search_checkpoint(
            fixture.snapshots[0],
            search_id=fixture.search_id,
            dataset_version_id="development-dataset-v1",
            evaluation_protocol_id="holdout-v1",
            configuration=saved_configuration,
        )

    def prepare(self, checkpoint=None, X=None, y=None, configuration=None):
        return prepare_search_resume(
            self.checkpoint if checkpoint is None else checkpoint,
            self.X if X is None else X,
            self.y if y is None else y,
            initial_parents=[self.parent],
            configuration=(
                self.configuration if configuration is None else configuration
            ),
        )

    def test_matching_inputs_return_independent_saved_state(self):
        state = self.prepare()
        self.assertEqual(state, self.checkpoint["state"])
        state["history"].clear()
        self.assertEqual(len(self.checkpoint["state"]["history"]), 1)

    def test_changed_features_labels_and_row_order_are_rejected(self):
        changed_X = self.X.copy()
        changed_X.loc[0, "value"] = 99.0
        changed_y = self.y.copy()
        changed_y.iloc[0] = 1
        cases = (
            (changed_X, self.y),
            (self.X, changed_y),
            (self.X.iloc[::-1], self.y.iloc[::-1]),
        )
        for X, y in cases:
            with self.subTest(X=X, y=y):
                with self.assertRaises(ValueError):
                    self.prepare(X=X, y=y)

    def test_changed_search_settings_are_rejected(self):
        for name, value in (
            ("offspring_per_parent", 2),
            ("survivor_count", 2),
            ("max_generations", 3),
            ("numeric_columns", []),
            ("categorical_columns", ["value"]),
            ("validation_fraction", 0.25),
            ("random_seed", 7),
            ("timeout_seconds", 10),
            ("crossover_per_pair", 1),
            ("max_evaluations", 10),
            ("search_timeout_seconds", 60),
        ):
            configuration = deepcopy(self.configuration)
            configuration[name] = value
            with self.subTest(setting=name):
                with self.assertRaises(ValueError):
                    self.prepare(configuration=configuration)

    def test_missing_fingerprint_or_required_setting_is_rejected(self):
        for name in ("data_fingerprints", "random_seed"):
            checkpoint = deepcopy(self.checkpoint)
            del checkpoint["configuration"][name]
            with self.subTest(missing=name):
                with self.assertRaises(ValueError):
                    self.prepare(checkpoint=checkpoint)

    def test_changed_initial_parent_is_rejected(self):
        self.parent["model"]["hyperparameters"]["C"] = 99.0
        with self.assertRaises(ValueError):
            self.prepare()

    def test_llm_enabled_checkpoint_is_rejected(self):
        checkpoint = deepcopy(self.checkpoint)
        checkpoint["configuration"]["llm_enabled"] = True
        with self.assertRaises(ValueError):
            self.prepare(checkpoint=checkpoint)

    def test_invalid_checkpoint_is_rejected_before_fingerprinting(self):
        checkpoint = deepcopy(self.checkpoint)
        checkpoint["state"]["total_evaluations"] += 1

        from unittest.mock import patch

        with patch(
            "backend.evolution.resume.fingerprint_classification_data"
        ) as fingerprint:
            with self.assertRaises(ValueError):
                self.prepare(checkpoint=checkpoint)
        fingerprint.assert_not_called()


if __name__ == "__main__":
    unittest.main()
