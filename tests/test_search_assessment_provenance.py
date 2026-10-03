import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from uuid import uuid4

import pandas as pd
import test_search_records as search_fixtures

from backend.agents.data_scientist import assess_classification_dataset
from backend.evolution.records import (
    build_assessed_search_record,
    load_search_record,
    save_search_record,
    validate_search_assessment,
    validate_search_record,
)
from backend.evolution.storage import LocalSearchStore
from backend.memory.assessment_records import (
    build_assessment_record,
    memory_record_hash,
    save_assessment_record,
)
from backend.memory.storage import LocalMemoryStore


class SearchAssessmentProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        root = Path(self.directory.name)
        self.assessments = LocalMemoryStore(root / "assessments")
        self.searches = LocalSearchStore(root / "searches")

        fixture = search_fixtures.SearchRecordTests(
            "test_valid_record_saves_and_reads_back"
        )
        fixture.setUp()
        self.legacy = deepcopy(fixture.record)
        self.X = pd.DataFrame({"value": list(range(10, 90, 10))})
        self.y = pd.Series([0, 1] * 4, name="target")
        assessment = assess_classification_dataset(
            self.X, self.y, validation_fraction=0.5, random_seed=42
        )
        self.source = build_assessment_record(
            assessment,
            self.X,
            self.y,
            dataset_version_id="development-v1",
            evaluation_protocol_id="half-v1",
        )
        save_assessment_record(self.source, self.assessments)
        self.configuration = {
            "numeric_columns": ["value"],
            "categorical_columns": [],
            "validation_fraction": 0.5,
            "random_seed": 42,
            "max_generations": 1,
        }
        self.response = {
            "assessment": deepcopy(assessment),
            "assessment_memory": {
                "record_id": self.source["record_id"],
                "sha256": memory_record_hash(self.source),
            },
            "search_result": deepcopy(fixture.result),
        }
        self.record = self.build()

    def build(self, **overrides):
        options = {
            "configuration": self.configuration,
            "assessment_store": self.assessments,
        }
        return build_assessed_search_record(
            self.response, **(options | overrides)
        )

    def test_linked_search_saves_and_loads_with_verified_source(self):
        save_search_record(
            self.record, self.searches, assessment_store=self.assessments
        )
        loaded = load_search_record(
            self.record["search_id"],
            self.searches,
            assessment_store=self.assessments,
        )
        self.assertEqual(loaded, self.record)
        self.assertEqual(
            loaded["configuration"]["data_fingerprints"]["development"],
            self.source["data_fingerprint"],
        )
        self.assertEqual(
            validate_search_assessment(loaded, self.assessments), self.source
        )

    def test_legacy_record_remains_valid_without_assessment_store(self):
        self.assertNotIn("assessment_reference", self.legacy)
        save_search_record(self.legacy, self.searches)
        loaded = load_search_record(self.legacy["search_id"], self.searches)
        self.assertEqual(loaded, self.legacy)

    def test_linked_search_requires_store_on_save_and_load(self):
        with self.assertRaisesRegex(ValueError, "assessment_store"):
            save_search_record(self.record, self.searches)
        self.assertEqual(list(self.searches.root.iterdir()), [])
        save_search_record(
            self.record, self.searches, assessment_store=self.assessments
        )
        with self.assertRaisesRegex(ValueError, "assessment_store"):
            load_search_record(self.record["search_id"], self.searches)

    def test_missing_source_prevents_publication(self):
        changed = deepcopy(self.record)
        changed["assessment_reference"]["record_id"] = str(uuid4())
        with self.assertRaises(FileNotFoundError):
            save_search_record(
                changed, self.searches, assessment_store=self.assessments
            )
        self.assertEqual(list(self.searches.root.iterdir()), [])

    def test_wrong_hash_and_metadata_prevent_publication(self):
        for change in ("hash", "dataset", "protocol"):
            changed = deepcopy(self.record)
            if change == "hash":
                changed["assessment_reference"]["sha256"] = "0" * 64
            elif change == "dataset":
                changed["dataset_version_id"] = "another-version"
            else:
                changed["evaluation_protocol_id"] = "another-protocol"
            with self.subTest(change=change):
                with self.assertRaises(ValueError):
                    save_search_record(
                        changed, self.searches,
                        assessment_store=self.assessments,
                    )
        self.assertEqual(list(self.searches.root.iterdir()), [])

    def test_changed_settings_and_fingerprint_are_rejected(self):
        for name, value in (
            ("numeric_columns", []),
            ("categorical_columns", ["value"]),
            ("validation_fraction", 0.25),
            ("random_seed", 7),
            ("data_fingerprints", {"development": {}}),
        ):
            changed = deepcopy(self.record)
            changed["configuration"][name] = value
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    validate_search_assessment(changed, self.assessments)

        changed = deepcopy(self.record)
        del changed["configuration"]["numeric_columns"]
        with self.assertRaises(ValueError):
            validate_search_assessment(changed, self.assessments)

    def test_changed_persisted_source_is_detected_on_readback(self):
        save_search_record(
            self.record, self.searches, assessment_store=self.assessments
        )
        changed = deepcopy(self.source)
        changed["dataset_version_id"] = "edited-version"
        path = self.assessments.root / f'{self.source["record_id"]}.json'
        path.write_text(json.dumps(changed, allow_nan=False), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "hash"):
            load_search_record(
                self.record["search_id"],
                self.searches,
                assessment_store=self.assessments,
            )

    def test_blocked_source_cannot_support_a_search(self):
        X = self.X.copy()
        X["copied_label"] = self.y
        assessment = assess_classification_dataset(
            X, self.y, validation_fraction=0.5, random_seed=42
        )
        source = build_assessment_record(
            assessment, X, self.y,
            dataset_version_id="development-v1",
            evaluation_protocol_id="half-v1",
        )
        save_assessment_record(source, self.assessments)
        changed = deepcopy(self.record)
        changed["assessment_reference"] = {
            "record_id": source["record_id"],
            "sha256": memory_record_hash(source),
        }
        with self.assertRaisesRegex(ValueError, "eligible_for_search"):
            validate_search_assessment(changed, self.assessments)

    def test_response_hash_and_assessment_must_match_source(self):
        original = deepcopy(self.response)
        for change in ("hash", "assessment"):
            self.response = deepcopy(original)
            if change == "hash":
                self.response["assessment_memory"]["sha256"] = "0" * 64
            else:
                self.response["assessment"]["profile"]["row_count"] = 999
            with self.subTest(change=change):
                with self.assertRaises(ValueError):
                    self.build()

    def test_conflicting_supplied_fingerprint_is_not_overwritten(self):
        configuration = deepcopy(self.configuration)
        configuration["data_fingerprints"] = {"development": {}}
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            self.build(configuration=configuration)
        self.assertEqual(configuration["data_fingerprints"]["development"], {})

    def test_reference_schema_rejects_malformed_values(self):
        for reference in (
            {},
            {"record_id": "invalid", "sha256": "0" * 64},
            {"record_id": self.source["record_id"], "sha256": "bad"},
            {
                "record_id": self.source["record_id"],
                "sha256": "0" * 64,
                "extra": True,
            },
        ):
            changed = deepcopy(self.record)
            changed["assessment_reference"] = reference
            with self.subTest(reference=reference):
                with self.assertRaises(ValueError):
                    validate_search_record(changed)

    def test_builder_does_not_share_inputs(self):
        original = deepcopy(self.record)
        self.response["assessment"]["profile"]["row_count"] = 999
        self.response["search_result"]["history"].clear()
        self.configuration["numeric_columns"].clear()
        self.assertEqual(self.record, original)


if __name__ == "__main__":
    unittest.main()
