from copy import deepcopy
import unittest
from uuid import uuid4

from backend.evolution.checkpoints import (
    build_search_checkpoint, validate_search_checkpoint,
)
from backend.evolution.records import build_search_record, validate_search_record
from backend.evolution.resume import prepare_search_resume
from backend.ml.fingerprints import fingerprint_classification_data

import test_feedback_guidance_integration as fixture


class CompactFeedbackRecordTests(unittest.TestCase):
    def setUp(self):
        self.owner = fixture.FeedbackGuidanceIntegrationTests()
        self.owner.setUp()
        self.states = []
        self.result = self.owner.search(
            llm_feedback_format="compact", on_checkpoint=self.states.append,
        )
        self.configuration = {
            "offspring_per_parent": 1,
            "survivor_count": 1,
            "max_generations": 3,
            "numeric_columns": ["amount"],
            "categorical_columns": [],
            "validation_fraction": 0.2,
            "random_seed": 17,
            "timeout_seconds": 30,
            "max_evaluations": 5,
            "data_fingerprints": {
                "development": fingerprint_classification_data(
                    self.owner.X, self.owner.y,
                ),
            },
        }
        self.record = build_search_record(
            self.result, dataset_version_id="compact-fixture",
            evaluation_protocol_id="development-holdout",
            configuration=self.configuration,
        )
        self.checkpoint = build_search_checkpoint(
            self.states[-1], search_id=str(uuid4()),
            dataset_version_id="compact-fixture",
            evaluation_protocol_id="development-holdout",
            configuration=self.configuration,
        )

    def test_result_and_checkpoint_preserve_matching_format(self):
        validate_search_record(self.record)
        validate_search_checkpoint(self.checkpoint)
        self.assertEqual(
            self.record["configuration"]["llm_feedback_format"], "compact"
        )
        self.assertEqual(
            self.checkpoint["configuration"]["llm_feedback_format"], "compact"
        )
        self.assertEqual(
            self.checkpoint["state"]["llm_feedback_format"], "compact"
        )
        self.assertNotIn("llm_feedback_format", self.configuration)

    def test_changed_configuration_or_missing_generation_format_is_rejected(self):
        changed = deepcopy(self.record)
        changed["configuration"]["llm_feedback_format"] = "legacy"
        with self.assertRaises(ValueError):
            validate_search_record(changed)
        changed = deepcopy(self.record)
        del changed["result"]["history"][0]["llm_feedback_format"]
        with self.assertRaises(ValueError):
            validate_search_record(changed)

    def test_removed_top_level_format_cannot_disguise_compact_history(self):
        changed = deepcopy(self.record)
        del changed["configuration"]["llm_feedback_format"]
        del changed["result"]["llm_feedback_format"]
        with self.assertRaises(ValueError):
            validate_search_record(changed)

    def test_removed_checkpoint_state_format_is_rejected(self):
        changed = deepcopy(self.checkpoint)
        del changed["state"]["llm_feedback_format"]
        with self.assertRaises(ValueError):
            validate_search_checkpoint(changed)

    def test_compact_checkpoint_cannot_resume_with_changed_format(self):
        configuration = deepcopy(self.checkpoint["configuration"])
        configuration["llm_feedback_format"] = "legacy"
        calls_before = len(self.owner.provider_calls)
        evaluations_before = len(self.owner.evaluated)
        with self.assertRaises(ValueError):
            prepare_search_resume(
                self.checkpoint, self.owner.X, self.owner.y,
                initial_parents=[self.owner.reference],
                configuration=configuration,
            )
        self.assertEqual(len(self.owner.provider_calls), calls_before)
        self.assertEqual(len(self.owner.evaluated), evaluations_before)

    def test_legacy_record_remains_valid_without_format_fields(self):
        owner = fixture.FeedbackGuidanceIntegrationTests()
        owner.setUp()
        result = owner.search()
        record = build_search_record(
            result, dataset_version_id="legacy-fixture",
            evaluation_protocol_id="development-holdout",
            configuration=self.configuration,
        )
        validate_search_record(record)
        self.assertNotIn("llm_feedback_format", record["configuration"])
        self.assertNotIn("llm_feedback_format", record["result"])


if __name__ == "__main__":
    unittest.main()
