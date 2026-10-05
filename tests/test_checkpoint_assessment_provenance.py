import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import test_resume_inputs as resume_fixtures

from backend.agents.assessed_search import run_assessed_population_search
from backend.agents.data_scientist import assess_classification_dataset
from backend.evolution.checkpoint_provenance import (
    latest_search_checkpoint,
    load_search_checkpoint,
    save_search_checkpoint,
    validate_checkpoint_assessment,
)
from backend.evolution.checkpoint_storage import LocalCheckpointStore
from backend.evolution.checkpoints import (
    build_search_checkpoint,
    validate_search_checkpoint,
)
from backend.evolution.resume import prepare_search_resume
from backend.evolution.search import run_population_search
from backend.memory.assessment_records import (
    build_assessment_record,
    memory_record_hash,
    save_assessment_record,
)
from backend.memory.storage import LocalMemoryStore


class CheckpointAssessmentProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        root = Path(self.directory.name)
        self.assessments = LocalMemoryStore(root / "assessments")
        self.checkpoints = LocalCheckpointStore(root / "checkpoints")

        fixture = resume_fixtures.ResumeInputTests(
            "test_matching_inputs_return_independent_saved_state"
        )
        fixture.setUp()
        self.X = fixture.X.copy(deep=True)
        self.y = fixture.y.copy(deep=True)
        self.parent = deepcopy(fixture.parent)
        self.configuration = deepcopy(fixture.configuration)
        self.legacy = deepcopy(fixture.checkpoint)

        assessment = assess_classification_dataset(
            self.X,
            self.y,
            validation_fraction=self.configuration["validation_fraction"],
            random_seed=self.configuration["random_seed"],
        )
        self.source = build_assessment_record(
            assessment, self.X, self.y,
            dataset_version_id=self.legacy["dataset_version_id"],
            evaluation_protocol_id=self.legacy["evaluation_protocol_id"],
        )
        save_assessment_record(self.source, self.assessments)
        self.reference = {
            "record_id": self.source["record_id"],
            "sha256": memory_record_hash(self.source),
        }
        self.linked = deepcopy(self.legacy)
        self.linked["assessment_reference"] = deepcopy(self.reference)

    def resume(self, checkpoint=None, X=None, store=True):
        return prepare_search_resume(
            self.linked if checkpoint is None else checkpoint,
            self.X if X is None else X,
            self.y,
            initial_parents=[self.parent],
            configuration=self.configuration,
            assessment_store=self.assessments if store else None,
        )

    def test_linked_checkpoint_saves_loads_and_resumes(self):
        save_search_checkpoint(
            self.linked, self.checkpoints,
            assessment_store=self.assessments,
        )
        loaded = load_search_checkpoint(
            self.linked["search_id"],
            self.linked["state"]["completed_generations"],
            self.checkpoints,
            assessment_store=self.assessments,
        )
        self.assertEqual(loaded, self.linked)
        self.assertEqual(
            latest_search_checkpoint(
                self.linked["search_id"], self.checkpoints,
                assessment_store=self.assessments,
            ),
            self.linked,
        )
        self.assertEqual(self.resume(), self.linked["state"])

    def test_legacy_checkpoint_remains_supported(self):
        save_search_checkpoint(self.legacy, self.checkpoints)
        loaded = load_search_checkpoint(
            self.legacy["search_id"],
            self.legacy["state"]["completed_generations"],
            self.checkpoints,
        )
        self.assertEqual(loaded, self.legacy)
        self.assertEqual(
            self.resume(checkpoint=self.legacy, store=False),
            self.legacy["state"],
        )

    def test_linked_operations_require_assessment_store(self):
        with self.assertRaisesRegex(ValueError, "assessment_store"):
            save_search_checkpoint(self.linked, self.checkpoints)
        with self.assertRaisesRegex(ValueError, "assessment_store"):
            self.resume(store=False)

        save_search_checkpoint(
            self.linked, self.checkpoints,
            assessment_store=self.assessments,
        )
        with self.assertRaisesRegex(ValueError, "assessment_store"):
            load_search_checkpoint(
                self.linked["search_id"],
                self.linked["state"]["completed_generations"],
                self.checkpoints,
            )

    def test_wrong_hash_or_missing_source_prevents_publication(self):
        wrong_hash = deepcopy(self.linked)
        wrong_hash["assessment_reference"]["sha256"] = "0" * 64
        missing = deepcopy(self.linked)
        missing["assessment_reference"]["record_id"] = str(uuid4())
        for record, error in (
            (wrong_hash, ValueError),
            (missing, FileNotFoundError),
        ):
            with self.subTest(record=record):
                with self.assertRaises(error):
                    save_search_checkpoint(
                        record, self.checkpoints,
                        assessment_store=self.assessments,
                    )
        self.assertEqual(
            list(self.checkpoints.root.rglob("*.json")), []
        )

    def test_changed_metadata_settings_or_fingerprint_is_rejected(self):
        changes = []
        record = deepcopy(self.linked)
        record["dataset_version_id"] = "another-version"
        changes.append(record)
        for name, value in (
            ("numeric_columns", []),
            ("random_seed", 7),
            ("validation_fraction", 0.25),
            ("data_fingerprints", {"development": {}}),
        ):
            record = deepcopy(self.linked)
            record["configuration"][name] = value
            changes.append(record)

        for record in changes:
            with self.subTest(record=record):
                with self.assertRaises(ValueError):
                    validate_checkpoint_assessment(record, self.assessments)

    def test_checkpoint_environment_must_match_source(self):
        changed = deepcopy(self.linked)
        changed["state"]["environment"]["python"] = "0.0.0"
        with self.assertRaisesRegex(ValueError, "environment"):
            validate_checkpoint_assessment(changed, self.assessments)

    def test_changed_persisted_source_fails_readback_and_resume(self):
        save_search_checkpoint(
            self.linked, self.checkpoints,
            assessment_store=self.assessments,
        )
        changed = deepcopy(self.source)
        changed["dataset_version_id"] = "edited-version"
        path = self.assessments.root / f'{self.source["record_id"]}.json'
        path.write_text(json.dumps(changed, allow_nan=False), encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "hash"):
            latest_search_checkpoint(
                self.linked["search_id"], self.checkpoints,
                assessment_store=self.assessments,
            )
        with self.assertRaisesRegex(ValueError, "hash"):
            self.resume()

    def test_changed_live_data_fails_linked_resume(self):
        changed = self.X.copy()
        changed.iloc[0, 0] = 999
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            self.resume(X=changed)

    def test_core_search_passes_store_to_failing_resume_guard(self):
        changed = deepcopy(self.linked)
        changed["assessment_reference"]["sha256"] = "0" * 64
        with patch(
            "backend.evolution.resume.prepare_search_resume",
            wraps=prepare_search_resume,
        ) as guard:
            with self.assertRaisesRegex(ValueError, "hash"):
                run_population_search(
                    [self.parent], self.X, self.y,
                    **self.configuration,
                    resume_checkpoint=changed,
                    assessment_store=self.assessments,
                )
        self.assertEqual(guard.call_count, 1)
        self.assertIs(
            guard.call_args.kwargs["assessment_store"], self.assessments
        )

    def test_gate_rejects_a_different_assessment_reference(self):
        changed = deepcopy(self.linked)
        changed["assessment_reference"]["record_id"] = str(uuid4())
        options = deepcopy(self.configuration)
        options.pop("numeric_columns")
        options.pop("categorical_columns")
        with patch(
            "backend.agents.assessed_search.run_population_search"
        ) as search:
            with self.assertRaisesRegex(ValueError, "differs from the search gate"):
                run_assessed_population_search(
                    [self.parent], self.X, self.y,
                    **options,
                    assessment_store=self.assessments,
                    dataset_version_id=self.source["dataset_version_id"],
                    evaluation_protocol_id=self.source["evaluation_protocol_id"],
                    resume_checkpoint=changed,
                )
        search.assert_not_called()

    def test_builder_copies_reference_and_schema_rejects_bad_reference(self):
        reference = deepcopy(self.reference)
        record = build_search_checkpoint(
            self.legacy["state"],
            search_id=self.legacy["search_id"],
            dataset_version_id=self.legacy["dataset_version_id"],
            evaluation_protocol_id=self.legacy["evaluation_protocol_id"],
            configuration=self.legacy["configuration"],
            assessment_reference=reference,
        )
        reference["sha256"] = "0" * 64
        self.assertEqual(record["assessment_reference"], self.reference)
        record["assessment_reference"]["record_id"] = "invalid"
        with self.assertRaises(ValueError):
            validate_search_checkpoint(record)

    def test_resume_state_does_not_share_checkpoint_data(self):
        original = deepcopy(self.linked)
        state = self.resume()
        state["history"].clear()
        state["next_parents"].clear()
        self.assertEqual(self.linked, original)


if __name__ == "__main__":
    unittest.main()
