import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import pandas as pd

from backend.agents.data_scientist import assess_classification_dataset
from backend.memory.assessment_records import (
    build_assessment_record,
    load_assessment_record,
    memory_record_hash,
    save_assessment_record,
    validate_assessment_record,
    verify_assessment_record,
)
from backend.memory.storage import LocalMemoryStore


class AssessmentRecordTests(unittest.TestCase):
    def setUp(self):
        self.X = pd.DataFrame({"value": range(10, 90, 10)})
        self.y = pd.Series([0, 1] * 4, name="target")
        self.assessment = assess_classification_dataset(
            self.X, self.y, validation_fraction=0.5
        )
        self.record = self.build()

    def build(self, X=None):
        return build_assessment_record(
            self.assessment,
            self.X if X is None else X,
            self.y,
            dataset_version_id="development-v1",
            evaluation_protocol_id="stratified-half-seed42-v1",
        )

    def test_record_saves_reads_back_and_verifies(self):
        with tempfile.TemporaryDirectory() as directory:
            store = LocalMemoryStore(directory)
            path = save_assessment_record(self.record, store)
            loaded = load_assessment_record(
                self.record["record_id"], LocalMemoryStore(directory)
            )

            self.assertTrue(path.is_file())
            self.assertEqual(loaded, self.record)
            verify_assessment_record(loaded, self.X, self.y)

            with self.assertRaises(FileExistsError):
                save_assessment_record(self.record, store)

    def test_record_is_independent_of_inputs(self):
        self.assessment["feature_recommendations"]["numeric_columns"].clear()
        self.X.iloc[0, 0] = 999
        self.y.iloc[0] = 1

        self.assertEqual(
            self.record["assessment"]["feature_recommendations"]
            ["numeric_columns"], ["value"]
        )
        self.assertEqual(
            self.record["assessment"]["profile"]["numeric_distribution"]
            ["columns"][0]["minimum"], 10.0
        )

    def test_builder_rejects_assessment_with_different_measured_data(self):
        changed = self.X + 100

        with self.assertRaisesRegex(ValueError, "does not match"):
            self.build(X=changed)

    def test_changed_features_targets_and_row_order_fail_verification(self):
        changed_X = self.X.copy()
        changed_X.iloc[0, 0] = 999
        changed_y = 1 - self.y
        pairs = [
            (changed_X, self.y),
            (self.X, changed_y),
            (self.X.iloc[::-1], self.y.iloc[::-1]),
        ]

        for X, y in pairs:
            with self.subTest(index=X.index.tolist()):
                with self.assertRaisesRegex(ValueError, "fingerprint"):
                    verify_assessment_record(self.record, X, y)

    def test_changed_environment_fails_verification(self):
        record = deepcopy(self.record)
        record["environment"]["python"] = "0.0.0"

        with self.assertRaisesRegex(ValueError, "environment"):
            verify_assessment_record(record, self.X, self.y)

    def test_invalid_identity_timestamp_and_labels_are_rejected(self):
        for field, value in (
            ("record_id", "not-a-uuid"),
            ("created_at", "2026-01-01T12:00:00"),
            ("dataset_version_id", " "),
            ("evaluation_protocol_id", ""),
        ):
            record = deepcopy(self.record)
            record[field] = value
            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    validate_assessment_record(record)

    def test_inconsistent_dimensions_cannot_be_saved(self):
        record = deepcopy(self.record)
        record["data_fingerprint"]["rows"] = 999

        with tempfile.TemporaryDirectory() as directory:
            store = LocalMemoryStore(directory)
            with self.assertRaises(ValueError):
                save_assessment_record(record, store)
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_changed_statistics_fail_recomputed_verification(self):
        record = deepcopy(self.record)
        record["assessment"]["profile"]["numeric_distribution"][
            "columns"
        ][0]["mean"] = 999

        with self.assertRaisesRegex(ValueError, "recomputed"):
            verify_assessment_record(record, self.X, self.y)

    def test_hash_is_canonical_and_changes_with_content(self):
        reordered = dict(reversed(list(self.record.items())))
        self.assertEqual(
            memory_record_hash(reordered), memory_record_hash(self.record)
        )

        changed = deepcopy(self.record)
        changed["dataset_version_id"] = "another-version"
        self.assertNotEqual(
            memory_record_hash(changed), memory_record_hash(self.record)
        )


if __name__ == "__main__":
    unittest.main()
