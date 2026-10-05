import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from backend.agents.assessment_memory import assess_with_memory
from backend.memory.storage import LocalMemoryStore


class AssessmentMemoryTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.store = LocalMemoryStore(self.directory.name)
        self.X = pd.DataFrame({"value": list(range(10, 90, 10))})
        self.y = pd.Series([0, 1] * 4, name="target")
        self.options = {
            "dataset_version_id": "development-v1",
            "evaluation_protocol_id": "half-v1",
            "validation_fraction": 0.5,
            "random_seed": 42,
        }

    def assess(self, X=None, y=None, **overrides):
        return assess_with_memory(
            self.X if X is None else X,
            self.y if y is None else y,
            self.store,
            **(self.options | overrides),
        )

    def test_first_call_creates_and_second_reuses_same_record(self):
        first = self.assess()
        second = self.assess()
        self.assertEqual(first["memory_source"], "created")
        self.assertEqual(second["memory_source"], "reused")
        self.assertEqual(
            first["assessment_record"], second["assessment_record"]
        )
        self.assertEqual(second["retrieval"]["verified_match_count"], 1)
        self.assertEqual(len(list(self.store.root.glob("*.json"))), 1)

    def test_reuse_does_not_publish_another_record(self):
        first = self.assess()
        with patch(
            "backend.agents.assessment_memory.save_assessment_record"
        ) as save:
            second = self.assess()
        save.assert_not_called()
        self.assertEqual(
            first["assessment_record"]["record_id"],
            second["assessment_record"]["record_id"],
        )

    def test_changed_data_creates_distinct_record(self):
        first = self.assess()
        changed = self.X.copy()
        changed.loc[0, "value"] = 15
        second = self.assess(X=changed)
        self.assertEqual(second["memory_source"], "created")
        self.assertNotEqual(
            first["assessment_record"]["data_fingerprint"],
            second["assessment_record"]["data_fingerprint"],
        )
        self.assertEqual(second["retrieval"]["excluded_counts"]["data_mismatch"], 1)

    def test_changed_context_creates_distinct_record(self):
        first = self.assess()
        for changes in (
            {"dataset_version_id": "development-v2"},
            {"evaluation_protocol_id": "another-protocol"},
            {"random_seed": 7},
            {"validation_fraction": 0.25},
        ):
            with self.subTest(changes=changes):
                result = self.assess(**changes)
                self.assertEqual(result["memory_source"], "created")
                self.assertNotEqual(
                    result["assessment_record"]["record_id"],
                    first["assessment_record"]["record_id"],
                )

    def test_blocked_assessment_remains_blocked_on_reuse(self):
        X = self.X.copy()
        X["copied_label"] = self.y
        first = self.assess(X=X)
        second = self.assess(X=X)
        self.assertEqual(first["assessment"]["status"], "blocked")
        self.assertEqual(second["assessment"]["status"], "blocked")
        self.assertEqual(second["memory_source"], "reused")

    def test_review_required_remains_review_required_on_reuse(self):
        X = self.X.copy()
        X["record_code"] = [f"record-{i}" for i in range(len(X))]
        first = self.assess(X=X)
        second = self.assess(X=X)
        self.assertEqual(first["assessment"]["status"], "review_required")
        self.assertEqual(second["assessment"]["status"], "review_required")
        self.assertEqual(second["memory_source"], "reused")

    def test_invalid_inputs_and_settings_publish_nothing(self):
        cases = [
            {"X": [1, 2]},
            {"y": [0, 1]},
            {"validation_fraction": True},
            {"random_seed": -1},
            {"dataset_version_id": " "},
            {"max_records": 0},
        ]
        for changes in cases:
            with self.subTest(changes=changes):
                with self.assertRaises(ValueError):
                    self.assess(**changes)
        self.assertEqual(list(self.store.root.iterdir()), [])

    def test_publication_failure_is_visible(self):
        with patch(
            "backend.agents.assessment_memory.save_assessment_record",
            side_effect=OSError("Publication failed"),
        ):
            with self.assertRaisesRegex(OSError, "Publication failed"):
                self.assess()
        self.assertEqual(list(self.store.root.iterdir()), [])

    def test_changed_readback_prevents_success(self):
        with patch(
            "backend.agents.assessment_memory.load_assessment_record",
            return_value={},
        ):
            with self.assertRaisesRegex(RuntimeError, "read back"):
                self.assess()

    def test_corrupt_memory_does_not_trigger_silent_replacement(self):
        (self.store.root / "invalid.json").write_text(
            "{}", encoding="utf-8"
        )
        with patch(
            "backend.agents.assessment_memory.save_assessment_record"
        ) as save:
            with self.assertRaises(ValueError):
                self.assess()
        save.assert_not_called()

    def test_inputs_and_returned_sections_are_independent(self):
        original_X = self.X.copy(deep=True)
        original_y = self.y.copy(deep=True)
        result = self.assess()
        result["assessment"]["profile"]["row_count"] = 999
        self.assertEqual(
            result["assessment_record"]["assessment"]["profile"]["row_count"],
            8,
        )
        result["assessment_record"]["assessment"]["profile"]["row_count"] = 777
        fresh = self.assess()
        self.assertEqual(fresh["assessment"]["profile"]["row_count"], 8)
        pd.testing.assert_frame_equal(self.X, original_X)
        pd.testing.assert_series_equal(self.y, original_y)


if __name__ == "__main__":
    unittest.main()
