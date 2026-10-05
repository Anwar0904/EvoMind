import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import pandas as pd

from backend.agents.data_scientist import assess_classification_dataset
from backend.memory.assessment_records import (
    build_assessment_record,
    save_assessment_record,
)
from backend.memory.retrieval import find_verified_assessments
from backend.memory.storage import LocalMemoryStore


class AssessmentRetrievalTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.store = LocalMemoryStore(self.directory.name)
        self.X = pd.DataFrame({"value": list(range(10, 90, 10))})
        self.y = pd.Series([0, 1] * 4, name="target")
        assessment = assess_classification_dataset(
            self.X, self.y, validation_fraction=0.5, random_seed=42
        )
        self.record = build_assessment_record(
            assessment,
            self.X,
            self.y,
            dataset_version_id="development-v1",
            evaluation_protocol_id="half-v1",
        )
        self.options = {
            "dataset_version_id": "development-v1",
            "evaluation_protocol_id": "half-v1",
            "validation_fraction": 0.5,
            "random_seed": 42,
        }

    def retrieve(self, **overrides):
        return find_verified_assessments(
            self.X, self.y, self.store, **(self.options | overrides)
        )

    def save(self, record=None):
        return save_assessment_record(
            self.record if record is None else record, self.store
        )

    def test_empty_store_returns_no_matches(self):
        report = self.retrieve()
        self.assertEqual(report["scanned_record_count"], 0)
        self.assertEqual(report["verified_match_count"], 0)
        self.assertEqual(report["records"], [])

    def test_exact_context_is_verified_and_returned(self):
        self.save()
        report = self.retrieve()
        self.assertEqual(report["records"], [self.record])
        self.assertEqual(report["verified_match_count"], 1)
        self.assertEqual(sum(report["excluded_counts"].values()), 0)

    def test_metadata_mismatch_is_excluded(self):
        self.save()
        for settings in (
            {"dataset_version_id": "another-version"},
            {"evaluation_protocol_id": "another-protocol"},
        ):
            with self.subTest(settings=settings):
                report = self.retrieve(**settings)
                self.assertEqual(report["records"], [])
                self.assertEqual(
                    report["excluded_counts"]["metadata_mismatch"], 1
                )

    def test_changed_values_labels_and_row_order_are_excluded(self):
        self.save()
        changed_X = self.X.copy()
        changed_X.loc[0, "value"] = 999
        cases = [
            (changed_X, self.y),
            (self.X, 1 - self.y),
            (self.X.iloc[::-1], self.y.iloc[::-1]),
        ]
        for X, y in cases:
            with self.subTest(X=X, y=y):
                report = find_verified_assessments(
                    X, y, self.store, **self.options
                )
                self.assertEqual(report["records"], [])
                self.assertEqual(
                    report["excluded_counts"]["data_mismatch"], 1
                )

    def test_split_mismatch_is_excluded(self):
        self.save()
        for settings in (
            {"validation_fraction": 0.25},
            {"random_seed": 7},
        ):
            with self.subTest(settings=settings):
                report = self.retrieve(**settings)
                self.assertEqual(
                    report["excluded_counts"]["split_mismatch"], 1
                )
                self.assertEqual(report["records"], [])

    def test_environment_mismatch_is_excluded(self):
        changed = deepcopy(self.record)
        changed["environment"]["python"] = "0.0.0"
        self.save(changed)
        report = self.retrieve()
        self.assertEqual(report["records"], [])
        self.assertEqual(
            report["excluded_counts"]["environment_mismatch"], 1
        )

    def test_newest_records_are_returned_with_explicit_limit(self):
        older = deepcopy(self.record)
        older["created_at"] = "2026-01-01T00:00:00+00:00"
        newer = deepcopy(self.record)
        newer["record_id"] = str(uuid4())
        newer["created_at"] = "2026-01-02T00:00:00+00:00"
        self.save(older)
        self.save(newer)
        report = self.retrieve(limit=1)
        self.assertEqual(report["scanned_record_count"], 2)
        self.assertEqual(report["verified_match_count"], 2)
        self.assertEqual(report["returned_record_count"], 1)
        self.assertEqual(report["records"], [newer])

    def test_matching_tampered_statistics_raise(self):
        changed = deepcopy(self.record)
        changed["assessment"]["profile"]["numeric_distribution"][
            "columns"
        ][0]["mean"] = 999
        self.save(changed)
        with self.assertRaisesRegex(ValueError, "recomputed"):
            self.retrieve()

    def test_corrupt_json_and_invalid_filename_raise(self):
        path = self.store.root / f'{self.record["record_id"]}.json'
        path.write_text("{broken", encoding="utf-8")
        with self.assertRaises(ValueError):
            self.retrieve()
        path.unlink()

        (self.store.root / "invalid.json").write_text(
            "{}", encoding="utf-8"
        )
        with self.assertRaisesRegex(ValueError, "filename"):
            self.retrieve()

    def test_scan_budget_rejects_partial_retrieval(self):
        self.save()
        second = deepcopy(self.record)
        second["record_id"] = str(uuid4())
        self.save(second)
        with self.assertRaisesRegex(ValueError, "max_records"):
            self.retrieve(limit=1, max_records=1)

    def test_invalid_settings_start_no_fingerprinting(self):
        cases = [
            {"limit": True},
            {"limit": 0},
            {"max_records": 0},
            {"limit": 2, "max_records": 1},
            {"random_seed": True},
            {"random_seed": -1},
            {"validation_fraction": float("nan")},
            {"validation_fraction": 1},
            {"dataset_version_id": " "},
            {"evaluation_protocol_id": None},
        ]
        with patch(
            "backend.memory.retrieval.fingerprint_classification_data"
        ) as fingerprint:
            for settings in cases:
                with self.subTest(settings=settings):
                    with self.assertRaises(ValueError):
                        self.retrieve(**settings)
            fingerprint.assert_not_called()

    def test_inputs_and_future_results_are_independent(self):
        self.save()
        original_X = self.X.copy(deep=True)
        original_y = self.y.copy(deep=True)
        report = self.retrieve()
        report["records"][0]["assessment"]["profile"]["row_count"] = 999
        fresh = self.retrieve()
        self.assertEqual(fresh["records"], [self.record])
        pd.testing.assert_frame_equal(self.X, original_X)
        pd.testing.assert_series_equal(self.y, original_y)

    def test_pending_files_are_ignored(self):
        self.save()
        (self.store.root / ".pending-example.json").write_text(
            "{unfinished", encoding="utf-8"
        )
        report = self.retrieve()
        self.assertEqual(report["scanned_record_count"], 1)
        self.assertEqual(report["records"], [self.record])


if __name__ == "__main__":
    unittest.main()
