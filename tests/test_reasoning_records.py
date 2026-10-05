import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import pandas as pd

from backend.agents.data_scientist import assess_classification_dataset
from backend.agents.data_scientist_reasoning import build_assessment_evidence
from backend.memory.assessment_records import (
    build_assessment_record,
    save_assessment_record,
)
from backend.memory.reasoning_records import (
    build_reasoning_record,
    load_reasoning_record,
    save_reasoning_record,
    validate_reasoning_record,
)
from backend.memory.storage import LocalMemoryStore


class ReasoningRecordTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        root = Path(self.directory.name)
        self.assessments = LocalMemoryStore(root / "assessments")
        self.reasoning = LocalMemoryStore(root / "reasoning")

        X = pd.DataFrame({"value": list(range(10, 90, 10))})
        y = pd.Series([0, 1] * 4, name="target")
        assessment = assess_classification_dataset(
            X, y, validation_fraction=0.5, random_seed=42
        )
        self.source = build_assessment_record(
            assessment,
            X,
            y,
            dataset_version_id="development-v1",
            evaluation_protocol_id="stratified-half-seed42-v1",
        )
        save_assessment_record(self.source, self.assessments)

        self.output = {
            "assessment_status": assessment["status"],
            "narrative_review_required": True,
            "reasoning": {
                "schema_version": "1.0",
                "agent": "data_scientist",
                "assessment_status": assessment["status"],
                "class_balance": "equal_counts",
                "summary": "The development dataset contains equal class counts.",
                "observations": [{
                    "evidence_id": "target",
                    "interpretation": "Both classes contain four rows.",
                }],
                "suggested_actions": [],
                "limitations": [
                    "These measurements do not certify absence of leakage."
                ],
            },
            "evidence": build_assessment_evidence(assessment),
        }
        self.record = build_reasoning_record(self.output, self.source)

    def test_record_reads_back_with_persisted_source(self):
        path = save_reasoning_record(
            self.record, self.reasoning, self.assessments
        )
        loaded = load_reasoning_record(
            self.record["record_id"],
            LocalMemoryStore(self.reasoning.root),
            LocalMemoryStore(self.assessments.root),
        )
        self.assertTrue(path.is_file())
        self.assertEqual(loaded, self.record)

    def test_existing_reasoning_cannot_be_replaced(self):
        path = save_reasoning_record(
            self.record, self.reasoning, self.assessments
        )
        original = path.read_bytes()
        with self.assertRaises(FileExistsError):
            save_reasoning_record(
                self.record, self.reasoning, self.assessments
            )
        self.assertEqual(path.read_bytes(), original)

    def test_missing_source_prevents_publication(self):
        missing_store = LocalMemoryStore(
            Path(self.directory.name) / "missing"
        )
        with self.assertRaises(FileNotFoundError):
            save_reasoning_record(
                self.record, self.reasoning, missing_store
            )
        self.assertEqual(list(self.reasoning.root.iterdir()), [])

    def test_changed_source_hash_prevents_publication(self):
        changed = deepcopy(self.record)
        changed["source_assessment"]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "hash"):
            save_reasoning_record(
                changed, self.reasoning, self.assessments
            )
        self.assertEqual(list(self.reasoning.root.iterdir()), [])

    def test_changed_persisted_source_is_detected_on_load(self):
        save_reasoning_record(
            self.record, self.reasoning, self.assessments
        )
        changed_source = deepcopy(self.source)
        changed_source["dataset_version_id"] = "changed-version"
        source_path = (
            self.assessments.root / f'{self.source["record_id"]}.json'
        )
        source_path.write_text(
            json.dumps(changed_source, allow_nan=False),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "hash"):
            load_reasoning_record(
                self.record["record_id"],
                self.reasoning,
                self.assessments,
            )

    def test_changed_evidence_is_rejected(self):
        changed = deepcopy(self.record)
        changed["reasoning_output"]["evidence"]["dataset"]["row_count"] = 999
        with self.assertRaisesRegex(ValueError, "evidence"):
            validate_reasoning_record(changed, self.source)

    def test_status_and_review_flag_cannot_be_changed(self):
        for field, value in (
            ("assessment_status", "blocked"),
            ("narrative_review_required", False),
        ):
            changed = deepcopy(self.record)
            changed["reasoning_output"][field] = value
            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    validate_reasoning_record(changed, self.source)

    def test_unknown_reference_and_wrong_balance_are_rejected(self):
        for change in ("reference", "balance"):
            changed = deepcopy(self.record)
            candidate = changed["reasoning_output"]["reasoning"]
            if change == "reference":
                candidate["observations"][0]["evidence_id"] = "unknown"
            else:
                candidate["class_balance"] = "unequal_counts"
            with self.subTest(change=change):
                with self.assertRaises(ValueError):
                    validate_reasoning_record(changed, self.source)

    def test_builder_does_not_share_mutable_inputs(self):
        original = deepcopy(self.record)
        self.output["evidence"]["dataset"]["row_count"] = 999
        self.output["reasoning"]["observations"].clear()
        self.source["assessment"]["profile"]["row_count"] = 999
        self.assertEqual(self.record, original)

    def test_invalid_json_fields_are_rejected_before_save(self):
        invalid_records = []
        for field, value in (
            ("record_id", "invalid"),
            ("created_at", "2026-10-03T10:00:00"),
            ("unexpected", True),
        ):
            changed = deepcopy(self.record)
            changed[field] = value
            invalid_records.append(changed)

        changed = deepcopy(self.record)
        changed["reasoning_output"]["evidence"]["dataset"]["row_count"] = (
            float("nan")
        )
        invalid_records.append(changed)

        for changed in invalid_records:
            with self.subTest(record=changed):
                with self.assertRaises(ValueError):
                    save_reasoning_record(
                        changed, self.reasoning, self.assessments
                    )
        self.assertEqual(list(self.reasoning.root.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
