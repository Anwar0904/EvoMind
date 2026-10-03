from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import pandas as pd

from backend.agents.comparison_supervisor import run_comparison_supervisor
from backend.agents.experiment_planner import AssessmentPlanningBlocked
from backend.memory.comparison_records import load_comparison_record
from backend.memory.storage import LocalMemoryStore


ROOT = Path(__file__).resolve().parents[1]
WORKER = "backend.agents.comparison_execution.evaluate_with_diagnostics"


class ComparisonSupervisorTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.assessment_store = LocalMemoryStore(root / "assessments")
        self.comparison_store = LocalMemoryStore(root / "comparisons")
        self.X = pd.DataFrame({"value": [1, 3, 2, 4, 5, 7, 6, 8]})
        self.y = pd.Series([0, 1] * 4, name="target")
        self.reference = json.loads(
            (ROOT / "contracts/examples/pipeline.v1.json").read_text(
                encoding="utf-8"
            )
        )
        self.report = {
            "schema_version": "1.0",
            "agent": "research",
            "assessment_status": "eligible_for_search",
            "objective": "Improve validation macro F1",
            "hypotheses": [{
                "hypothesis_id": "H1",
                "comparison": "standard_scaling_vs_no_scaling",
                "evidence_ids": ["column/0"],
                "rationale": "Compare numeric scaling with other settings fixed.",
            }],
            "limitations": ["A single small holdout cannot establish generalization."],
        }
        self.client = Mock()
        self.client.generate.return_value = json.dumps(self.report)
        self.diagnostics = {
            "metrics": {"accuracy": 0.75, "f1_macro": 0.70},
            "converged": True,
            "warnings": [],
        }

    def run_cycle(self, **changes):
        arguments = {
            "assessment_store": self.assessment_store,
            "comparison_store": self.comparison_store,
            "dataset_version_id": "development-v1",
            "evaluation_protocol_id": "holdout-v1",
            "validation_fraction": 0.5,
            "random_seed": 17,
            "max_evaluations": 2,
            "timeout_seconds": 5,
        }
        arguments.update(changes)
        return run_comparison_supervisor(
            self.X, self.y, self.reference, self.client, **arguments
        )

    def saved_assessments(self):
        return list(self.assessment_store.root.glob("*.json"))

    def saved_comparisons(self):
        return list(self.comparison_store.root.glob("*.json"))

    def test_complete_cycle_persists_and_reviews_verified_record(self):
        with patch(WORKER, return_value=deepcopy(self.diagnostics)) as worker:
            output = self.run_cycle()
        self.assertEqual(worker.call_count, 2)
        self.client.generate.assert_called_once()
        self.assertEqual(output["status"], "review_required")
        self.assertFalse(output["promotion_allowed"])
        self.assertEqual(output["assessment_memory"]["memory_source"], "created")
        record = output["comparison_record"]
        loaded = load_comparison_record(record["record_id"], self.comparison_store)
        self.assertEqual(record, loaded)
        self.assertEqual(
            output["critic_review"]["source_comparison"]["record_id"],
            record["record_id"],
        )
        self.assertEqual(
            output["critic_review"]["reviews"][0]["outcome"],
            "no_material_difference",
        )
        self.assertEqual(len(self.saved_assessments()), 1)
        self.assertEqual(len(self.saved_comparisons()), 1)
        self.assertTrue(Path(output["saved_comparison_path"]).is_file())

    def test_second_cycle_reuses_assessment_and_creates_new_comparison(self):
        with patch(WORKER, return_value=deepcopy(self.diagnostics)):
            first = self.run_cycle()
            second = self.run_cycle()
        self.assertEqual(second["assessment_memory"]["memory_source"], "reused")
        self.assertEqual(
            first["assessment_memory"]["assessment_record"],
            second["assessment_memory"]["assessment_record"],
        )
        self.assertNotEqual(
            first["comparison_record"]["record_id"],
            second["comparison_record"]["record_id"],
        )
        self.assertEqual(len(self.saved_assessments()), 1)
        self.assertEqual(len(self.saved_comparisons()), 2)

    def test_blocked_assessment_starts_no_research_or_worker(self):
        self.X["target_copy"] = self.y
        with patch(WORKER) as worker:
            with self.assertRaises(AssessmentPlanningBlocked):
                self.run_cycle()
        self.client.generate.assert_not_called()
        worker.assert_not_called()
        self.assertEqual(self.saved_comparisons(), [])

    def test_review_required_assessment_starts_no_research_or_worker(self):
        with patch(
            "backend.agents.comparison_supervisor.assess_with_memory",
            return_value={"assessment": {"status": "review_required"}},
        ), patch(WORKER) as worker:
            with self.assertRaises(AssessmentPlanningBlocked):
                self.run_cycle()
        self.client.generate.assert_not_called()
        worker.assert_not_called()
        self.assertEqual(self.saved_comparisons(), [])

    def test_invalid_controls_publish_nothing_and_start_no_client(self):
        for changes in (
            {"max_evaluations": True},
            {"max_hypotheses": True},
            {"max_hypotheses": 0},
            {"max_hypotheses": 4},
            {"max_evaluations": 1},
            {"timeout_seconds": 0},
            {"research_timeout_seconds": float("nan")},
            {"minimum_absolute_delta": -0.1},
            {"validation_fraction": 1},
            {"random_seed": True},
            {"max_records": 0},
            {"objective": " "},
            {"dataset_version_id": " "},
            {"comparison_store": object()},
        ):
            with self.subTest(changes=changes), patch(WORKER) as worker:
                with self.assertRaises(ValueError):
                    self.run_cycle(**changes)
                worker.assert_not_called()
        self.client.generate.assert_not_called()
        self.assertEqual(self.saved_assessments(), [])
        self.assertEqual(self.saved_comparisons(), [])

    def test_invalid_reference_publishes_nothing(self):
        self.reference["model"]["hyperparameters"]["C"] = -1
        with patch(WORKER) as worker:
            with self.assertRaises(ValueError):
                self.run_cycle()
        self.client.generate.assert_not_called()
        worker.assert_not_called()
        self.assertEqual(self.saved_assessments(), [])

    def test_research_failure_preserves_assessment_and_starts_no_worker(self):
        self.client.generate.side_effect = RuntimeError("Client unavailable")
        with patch(WORKER) as worker:
            with self.assertRaisesRegex(RuntimeError, "Client unavailable"):
                self.run_cycle()
        worker.assert_not_called()
        self.assertEqual(len(self.saved_assessments()), 1)
        self.assertEqual(self.saved_comparisons(), [])

    def test_invalid_research_starts_no_worker_or_comparison_publication(self):
        self.client.generate.return_value = "{}"
        with patch(WORKER) as worker:
            with self.assertRaises(ValueError):
                self.run_cycle()
        worker.assert_not_called()
        self.assertEqual(self.saved_comparisons(), [])

    def test_insufficient_budget_rejects_whole_plan_before_workers(self):
        second = deepcopy(self.report["hypotheses"][0])
        second.update(
            hypothesis_id="H2",
            comparison="class_weight_none_vs_balanced",
            evidence_ids=["target"],
        )
        self.report["hypotheses"].append(second)
        self.client.generate.return_value = json.dumps(self.report)
        with patch(WORKER) as worker:
            with self.assertRaises(ValueError):
                self.run_cycle()
        worker.assert_not_called()
        self.assertEqual(self.saved_comparisons(), [])

    def test_worker_failures_are_persisted_and_reviewed_as_inconclusive(self):
        with patch(WORKER, side_effect=TimeoutError("Timed out")) as worker:
            output = self.run_cycle()
        self.assertEqual(worker.call_count, 2)
        result = output["comparison_record"]["result"]
        self.assertEqual(result["failed_evaluations"], 2)
        self.assertIsNone(result["comparisons"][0]["f1_macro_delta"])
        self.assertEqual(
            output["critic_review"]["reviews"][0]["outcome"],
            "inconclusive_failure",
        )
        self.assertFalse(output["promotion_allowed"])

    def test_publication_failure_produces_no_successful_review(self):
        with patch(WORKER, return_value=deepcopy(self.diagnostics)), patch(
            "backend.agents.comparison_supervisor.save_comparison_record",
            side_effect=OSError("Publication failed"),
        ), patch(
            "backend.agents.comparison_supervisor.critique_comparison_record"
        ) as critic:
            with self.assertRaisesRegex(OSError, "Publication failed"):
                self.run_cycle()
        critic.assert_not_called()
        self.assertEqual(len(self.saved_assessments()), 1)
        self.assertEqual(self.saved_comparisons(), [])

    def test_changed_readback_is_rejected_before_critic(self):
        def altered_readback(record_id, store):
            record = load_comparison_record(record_id, store)
            record["dataset_version_id"] = "changed-version"
            return record

        with patch(WORKER, return_value=deepcopy(self.diagnostics)), patch(
            "backend.agents.comparison_supervisor.load_comparison_record",
            side_effect=altered_readback,
        ), patch(
            "backend.agents.comparison_supervisor.critique_comparison_record"
        ) as critic:
            with self.assertRaisesRegex(ValueError, "changed during readback"):
                self.run_cycle()
        critic.assert_not_called()
        self.assertEqual(len(self.saved_comparisons()), 1)

    def test_controls_are_forwarded_to_research_workers_and_critic(self):
        with patch(WORKER, return_value=deepcopy(self.diagnostics)) as worker:
            output = self.run_cycle(
                research_timeout_seconds=12,
                minimum_absolute_delta=0.05,
            )
        self.assertEqual(self.client.generate.call_args.kwargs["timeout_seconds"], 12)
        response_schema = self.client.generate.call_args.kwargs["schema"]
        self.assertEqual(response_schema["properties"]["hypotheses"]["maxItems"], 1)
        for call in worker.call_args_list:
            self.assertEqual(call.kwargs["timeout_seconds"], 5)
            self.assertEqual(call.kwargs["validation_fraction"], 0.5)
            self.assertEqual(call.kwargs["random_seed"], 17)
        self.assertEqual(output["critic_review"]["minimum_absolute_delta"], 0.05)

    def test_inputs_outputs_and_saved_records_are_independent(self):
        original_X = self.X.copy(deep=True)
        original_y = self.y.copy(deep=True)
        original_reference = deepcopy(self.reference)
        with patch(WORKER, return_value=deepcopy(self.diagnostics)):
            output = self.run_cycle()
        record_id = output["comparison_record"]["record_id"]
        output["assessment_memory"]["assessment"]["profile"]["row_count"] = 999
        self.assertEqual(output["comparison_record"]["assessment"]["profile"]["row_count"], 8)
        output["comparison_record"]["result"]["comparisons"].clear()
        self.assertEqual(
            len(load_comparison_record(record_id, self.comparison_store)["result"]["comparisons"]),
            1,
        )
        pd.testing.assert_frame_equal(self.X, original_X)
        pd.testing.assert_series_equal(self.y, original_y)
        self.assertEqual(self.reference, original_reference)


if __name__ == "__main__":
    unittest.main()
