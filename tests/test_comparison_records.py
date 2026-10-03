import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import test_comparison_execution as execution_tests

from backend.agents.comparison_execution import execute_comparison_plan
from backend.memory.comparison_records import (
    build_comparison_record,
    load_comparison_record,
    save_comparison_record,
    validate_comparison_record,
    verify_comparison_record,
)
from backend.memory.storage import LocalMemoryStore


class ComparisonRecordTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.store = LocalMemoryStore(self.root)

        fixture = execution_tests.ComparisonExecutionTests(
            "test_complete_execution_reports_measured_deltas_and_counts"
        )
        fixture.setUp()
        self.X = fixture.X.copy()
        self.y = fixture.y.copy()
        self.plan = deepcopy(fixture.plan)
        self.research = deepcopy(fixture.research)
        self.assessment = deepcopy(fixture.assessment)
        self.reference = deepcopy(fixture.reference)
        self.diagnostics = deepcopy(fixture.diagnostics)

        with patch(
            execution_tests.WORKER, return_value=self.diagnostics
        ):
            self.result = execute_comparison_plan(
                self.plan, self.research, self.assessment,
                self.reference, self.X, self.y,
            )
        self.record = self.build()

    def build(self, **overrides):
        inputs = {
            "result": self.result,
            "plan": self.plan,
            "research": self.research,
            "assessment": self.assessment,
            "reference_pipeline": self.reference,
            "X": self.X,
            "y": self.y,
            "dataset_version_id": "demo-development-v1",
            "evaluation_protocol_id": "holdout-half-seed17-v1",
        }
        inputs.update(overrides)
        return build_comparison_record(**inputs)

    def test_record_reads_back_from_new_store_and_verifies(self):
        path = save_comparison_record(self.record, self.store)
        loaded = load_comparison_record(
            self.record["record_id"], LocalMemoryStore(self.root)
        )
        self.assertEqual(path.name, self.record["record_id"] + ".json")
        self.assertEqual(loaded, self.record)
        verify_comparison_record(loaded, self.X, self.y)

    def test_existing_record_cannot_be_overwritten(self):
        path = save_comparison_record(self.record, self.store)
        original = path.read_bytes()
        with self.assertRaises(FileExistsError):
            save_comparison_record(self.record, self.store)
        self.assertEqual(path.read_bytes(), original)

    def test_builder_and_loaded_records_are_independent(self):
        original = deepcopy((
            self.result, self.plan, self.research,
            self.assessment, self.reference,
        ))
        changed = self.build()
        changed["result"]["comparisons"][0]["baseline"]["metrics"]["accuracy"] = 0
        changed["plan"]["settings"]["numeric_columns"].clear()
        self.assertEqual(
            (
                self.result, self.plan, self.research,
                self.assessment, self.reference,
            ),
            original,
        )

        save_comparison_record(self.record, self.store)
        loaded = load_comparison_record(self.record["record_id"], self.store)
        loaded["research"]["limitations"].clear()
        fresh = load_comparison_record(self.record["record_id"], self.store)
        self.assertEqual(fresh, self.record)

    def test_changed_values_labels_and_row_order_fail_live_verification(self):
        changed_X = self.X.copy()
        changed_X.iloc[0, 0] = 999
        changed_y = self.y.copy()
        changed_y.iloc[0] = 1
        for X, y in [
            (changed_X, self.y),
            (self.X, changed_y),
            (self.X.iloc[::-1], self.y.iloc[::-1]),
        ]:
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                verify_comparison_record(self.record, X, y)

    def test_builder_rejects_execution_fingerprint_for_other_data(self):
        changed = self.X.copy()
        changed.iloc[0, 0] = 999
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            self.build(X=changed)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_altered_source_hash_settings_and_order_are_rejected(self):
        changes = [
            lambda r: r["result"].update(plan_sha256="0" * 64),
            lambda r: r["research"]["limitations"].append("Changed source."),
            lambda r: r["reference_pipeline"]["model"]["hyperparameters"].update(C=2),
            lambda r: r["result"]["settings"].update(random_seed=42),
            lambda r: r["result"]["comparisons"].reverse(),
        ]
        for change in changes:
            changed = deepcopy(self.record)
            change(changed)
            with self.assertRaises(ValueError):
                save_comparison_record(changed, self.store)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_wrong_counts_and_deltas_are_rejected(self):
        changes = [
            lambda r: r["result"].update(attempted_evaluations=4),
            lambda r: r["result"].update(completed_evaluations=5),
            lambda r: r["result"].update(failed_evaluations=1),
            lambda r: r["result"]["comparisons"][0].update(f1_macro_delta=0.2),
        ]
        for change in changes:
            changed = deepcopy(self.record)
            change(changed)
            with self.assertRaises(ValueError):
                validate_comparison_record(changed)

    def test_convergence_and_comparison_status_must_agree(self):
        changed = deepcopy(self.record)
        baseline = changed["result"]["comparisons"][0]["baseline"]
        baseline["converged"] = False
        baseline["warnings"] = [{
            "category": "ConvergenceWarning",
            "message": "Iteration limit reached.",
        }]
        with self.assertRaisesRegex(ValueError, "status"):
            validate_comparison_record(changed)

        changed["result"]["comparisons"][0]["status"] = "not_converged"
        validate_comparison_record(changed)
        save_comparison_record(changed, self.store)
        loaded = load_comparison_record(changed["record_id"], self.store)
        self.assertFalse(
            loaded["result"]["comparisons"][0]["baseline"]["converged"]
        )

    def test_failed_evaluations_are_preserved_with_null_delta(self):
        with patch(
            execution_tests.WORKER, side_effect=TimeoutError("Timeout")
        ):
            result = execute_comparison_plan(
                self.plan, self.research, self.assessment,
                self.reference, self.X, self.y,
            )
        record = self.build(result=result)
        save_comparison_record(record, self.store)
        loaded = load_comparison_record(record["record_id"], self.store)
        self.assertEqual(loaded["result"]["failed_evaluations"], 6)
        for comparison in loaded["result"]["comparisons"]:
            self.assertEqual(comparison["status"], "incomplete")
            self.assertIsNone(comparison["f1_macro_delta"])
            self.assertIsNone(comparison["baseline"]["metrics"])

    def test_contradictory_failure_diagnostics_are_rejected(self):
        changed = deepcopy(self.record)
        baseline = changed["result"]["comparisons"][0]["baseline"]
        baseline["status"] = "failed"
        baseline["error"] = {
            "code": "EXECUTION_FAILED", "exception_type": "RuntimeError",
        }
        with self.assertRaises(ValueError):
            validate_comparison_record(changed)

    def test_invalid_identity_timestamp_labels_and_nonfinite_values_are_rejected(self):
        changes = [
            lambda r: r.update(record_id="../invalid"),
            lambda r: r.update(created_at="2026-10-03T12:00:00"),
            lambda r: r.update(dataset_version_id=" "),
            lambda r: r.update(evaluation_protocol_id=" "),
            lambda r: r["result"].update(duration_seconds=float("nan")),
            lambda r: r["result"]["comparisons"][0]["baseline"].update(
                duration_seconds=True
            ),
            lambda r: r.update(unexpected=True),
        ]
        for change in changes:
            changed = deepcopy(self.record)
            change(changed)
            with self.assertRaises(ValueError):
                save_comparison_record(changed, self.store)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_fingerprint_dimensions_must_match_assessment(self):
        changed = deepcopy(self.record)
        changed["result"]["development_fingerprint"]["feature_count"] += 1
        with self.assertRaisesRegex(ValueError, "dimensions"):
            validate_comparison_record(changed)

    def test_corrupted_persisted_delta_is_rejected_on_load(self):
        path = save_comparison_record(self.record, self.store)
        changed = deepcopy(self.record)
        changed["result"]["comparisons"][0]["f1_macro_delta"] = 0.5
        path.write_text(json.dumps(changed), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "delta"):
            load_comparison_record(self.record["record_id"], self.store)


if __name__ == "__main__":
    unittest.main()
