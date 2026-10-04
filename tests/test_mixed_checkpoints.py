from copy import deepcopy
import json
import tempfile
import unittest
from unittest.mock import patch
from uuid import uuid4

import test_mixed_population_search as population_tests

from backend.evolution import search
from backend.evolution.checkpoint_storage import LocalCheckpointStore
from backend.evolution.checkpoints import (
    build_search_checkpoint, validate_search_checkpoint,
)
from backend.evolution.records import (
    build_search_record, validate_search_record,
)
from backend.evolution.search_space import classification_search_space
from backend.ml.fingerprints import fingerprint_classification_data


class MixedCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.fixture = population_tests.MixedPopulationSearchTests(
            "test_two_fit_cap_evaluates_both_starting_references"
        )
        self.fixture.setUp()
        self.configuration = {
            "offspring_per_parent": 2, "survivor_count": 2,
            "max_generations": 3,
            "numeric_columns": ["value"], "categorical_columns": [],
            "validation_fraction": 0.5, "random_seed": 17,
            "timeout_seconds": 30, "max_evaluations": 8,
            "data_fingerprints": {
                "development": fingerprint_classification_data(
                    self.fixture.fixture.X, self.fixture.fixture.y,
                )
            },
        }
        states = []
        with patch.object(
            search, "evaluate_population", side_effect=self.fixture.evaluate,
        ):
            self.full = self.fixture.run_search(on_checkpoint=states.append)
        self.checkpoint = build_search_checkpoint(
            states[0], search_id=str(uuid4()),
            dataset_version_id="mixed-test-data",
            evaluation_protocol_id="mixed-test-protocol",
            configuration=self.configuration,
        )

    def test_saved_checkpoint_resumes_without_repeating_cached_fits(self):
        with tempfile.TemporaryDirectory() as directory:
            store = LocalCheckpointStore(directory)
            store.save(self.checkpoint)
            restored = store.load(self.checkpoint["search_id"], 1)
        self.assertEqual(restored, self.checkpoint)
        with patch.object(
            search, "evaluate_population", side_effect=self.fixture.evaluate,
        ) as worker:
            resumed = self.fixture.run_search(resume_checkpoint=restored)
        self.assertEqual(resumed["history"], self.full["history"])
        self.assertEqual(resumed["best_pipeline"], self.full["best_pipeline"])
        self.assertEqual(resumed["total_evaluations"], 8)
        newly_evaluated = sum(
            len(call.args[0]) for call in worker.call_args_list
        )
        self.assertEqual(
            newly_evaluated,
            8 - restored["state"]["total_evaluations"],
        )

    def test_search_record_preserves_grid_identity_and_independent_snapshots(self):
        record = build_search_record(
            self.full,
            dataset_version_id="mixed-test-data",
            evaluation_protocol_id="mixed-test-protocol",
            configuration=self.configuration,
        )
        validate_search_record(record)
        self.assertEqual(
            record["configuration"]["search_space"],
            record["result"]["search_space"],
        )
        self.assertEqual(json.loads(json.dumps(record, allow_nan=False)), record)
        record["result"]["search_space"]["family_counts"]["random_forest"] = 0
        self.assertEqual(self.full["search_space"]["family_counts"]["random_forest"], 648)
        with self.assertRaises(ValueError):
            validate_search_record(record)

    def test_resume_cannot_drop_or_change_grid_bounds(self):
        with patch.object(search, "evaluate_population") as worker:
            with self.assertRaisesRegex(ValueError, "search_space"):
                self.fixture.run_search(
                    search_space=None, resume_checkpoint=self.checkpoint,
                )
        worker.assert_not_called()

        reference = deepcopy(self.fixture.fixture.reference)
        reference["model"]["hyperparameters"]["max_iter"] = 6000
        changed = classification_search_space(reference)
        self.fixture.parents = deepcopy(changed["reference_pipelines"])
        with patch.object(search, "evaluate_population") as worker:
            with self.assertRaisesRegex(ValueError, "search_space"):
                self.fixture.run_search(
                    search_space=changed, resume_checkpoint=self.checkpoint,
                )
        worker.assert_not_called()

    def test_fabricated_grid_identity_is_rejected_before_resume(self):
        altered = deepcopy(self.checkpoint)
        for description in (
            altered["configuration"]["search_space"],
            altered["state"]["search_space"],
        ):
            description["space_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "identity"):
            validate_search_checkpoint(altered)
        with patch.object(search, "evaluate_population") as worker:
            with self.assertRaises(ValueError):
                self.fixture.run_search(resume_checkpoint=altered)
        worker.assert_not_called()


if __name__ == "__main__":
    unittest.main()
