from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import Mock

from backend.evolution.feedback_candidate_selector import FeedbackCandidateSelector
from backend.evolution.search_space import classification_search_space
from backend.agents.comparison_execution import memory_record_hash


ROOT = Path(__file__).resolve().parents[1]


class FeedbackCandidateSelectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        reference = json.loads((ROOT / "contracts/examples/pipeline.v1.json").read_text())
        reference["model"]["hyperparameters"].update(C=1.0, max_iter=5000)
        cls.space = classification_search_space(reference)

    def setUp(self):
        self.measured = [{"pipeline": deepcopy(self.space["candidates"][0]),
                          "metrics": {"f1_macro": 0.7}, "converged": True}]
        self.failed = [{"pipeline": deepcopy(self.space["candidates"][1]),
                        "error_type": "TimeoutError", "error": "private failure"}]
        self.pending = [deepcopy(self.space["candidates"][2])]
        self.provider = Mock()
        self.selected = None
        def choose(prompt, *, schema, timeout_seconds):
            self.prompt = json.loads(prompt.split("\n", 1)[1])
            self.selected = self.prompt["candidates"][0]
            return json.dumps({"pool_sha256": self.prompt["pool_sha256"],
                               "candidate_id": self.selected["candidate_id"]})
        self.provider.generate.side_effect = choose
        self.bridge = FeedbackCandidateSelector(self.provider, self.space)

    def propose(self, **options):
        defaults = {"read_current_known": lambda: [], "remaining_evaluations": 1}
        defaults.update(options)
        return self.bridge.propose(self.measured, self.failed, self.pending, **defaults)

    def test_ready_proposal_excludes_all_input_states(self):
        reader = Mock(return_value=[])
        result = self.propose(read_current_known=reader)
        self.assertEqual(result["status"], "ready")
        ids = {memory_record_hash(item) for item in [self.measured[0]["pipeline"],
                self.failed[0]["pipeline"], *self.pending]}
        self.assertTrue(ids.isdisjoint(entry["candidate_id"]
                        for entry in result["selection"]["pool"]["candidates"]))
        self.assertEqual(result["candidate_id"], memory_record_hash(result["pipeline"]))
        reader.assert_called_once_with()
        self.assertEqual(result["model_calls"], 1)

    def test_existing_compact_feedback_has_scores_without_raw_messages(self):
        result = self.propose()
        feedback = json.loads(self.prompt["measured_feedback"])
        self.assertEqual(feedback["format"], "compact_measured_feedback_v1")
        self.assertEqual(feedback["best_converged"][0]["f1_macro"], 0.7)
        self.assertEqual(feedback["recent_failures"][0]["error_type"], "TimeoutError")
        self.assertNotIn("private failure", json.dumps(feedback))
        self.assertEqual(result["feedback_sha256"], memory_record_hash(feedback))

    def test_newly_pending_selection_is_blocked_after_provider_return(self):
        result = self.propose(read_current_known=lambda: [self.selected["pipeline"]])
        self.assertEqual(result["status"], "stale_candidate")
        self.assertIsNone(result["pipeline"])
        self.assertEqual(result["selection"]["status"], "selected")
        self.assertEqual(self.provider.generate.call_count, 1)

    def test_numeric_variant_of_newly_known_selection_is_blocked(self):
        def reader():
            pipeline = deepcopy(self.selected["pipeline"])
            params = pipeline["model"]["hyperparameters"]
            for key in ("max_iter", "n_estimators", "min_samples_leaf"):
                if key in params:
                    params[key] = float(params[key])
            return [pipeline]
        self.assertEqual(self.propose(read_current_known=reader)["status"], "stale_candidate")

    def test_reader_failure_or_invalid_snapshot_prevents_handoff(self):
        for reader in (Mock(side_effect=RuntimeError("private")), lambda: [{}]):
            bridge = FeedbackCandidateSelector(self.provider, self.space)
            result = bridge.propose(self.measured, self.failed, self.pending,
                                    read_current_known=reader, remaining_evaluations=1)
            self.assertEqual(result["status"], "admission_failed")
            self.assertIsNone(result["pipeline"])
            self.assertNotIn("private", json.dumps(result))

    def test_no_measured_feedback_starts_no_provider_call(self):
        result = self.bridge.propose([], self.failed, self.pending,
                                    read_current_known=lambda: [], remaining_evaluations=1)
        self.assertEqual(result["status"], "feedback_not_ready")
        self.provider.generate.assert_not_called()

    def test_zero_fit_budget_starts_no_provider_call(self):
        self.assertEqual(self.propose(remaining_evaluations=0)["status"], "fit_budget_exhausted")
        self.provider.generate.assert_not_called()

    def test_complete_exhaustion_starts_no_provider_call(self):
        self.pending = deepcopy(self.space["candidates"])
        self.assertEqual(self.propose()["status"], "exhausted")
        self.provider.generate.assert_not_called()

    def test_rejection_consumes_call_and_does_not_read_current_state(self):
        self.provider.generate.side_effect = None
        self.provider.generate.return_value = '{}'
        reader = Mock(return_value=[])
        first = self.propose(read_current_known=reader)
        self.assertEqual(first["status"], "rejected")
        self.assertIsNone(first["pipeline"])
        self.propose(read_current_known=reader)
        self.assertEqual(self.propose(read_current_known=reader)["status"], "call_budget_exhausted")
        self.assertEqual(self.provider.generate.call_count, 2)
        reader.assert_not_called()

    def test_malformed_score_or_grid_context_starts_no_provider_call(self):
        for score in (True, -1, 2, float("nan"), None):
            self.measured[0]["metrics"]["f1_macro"] = score
            with self.assertRaises(ValueError):
                self.propose()
        self.measured[0]["metrics"]["f1_macro"] = 0.7
        self.measured[0]["pipeline"]["model"]["hyperparameters"]["C"] = 0.3
        with self.assertRaises(ValueError):
            self.propose()
        self.provider.generate.assert_not_called()

    def test_nonconverged_score_is_retained_with_existing_diagnostic(self):
        self.measured[0]["converged"] = False
        self.measured[0]["warnings"] = [{"category": "ConvergenceWarning", "message": "private"}]
        self.propose()
        feedback = json.loads(self.prompt["measured_feedback"])
        self.assertEqual(feedback["best_converged"], [])
        self.assertFalse(feedback["recent_measured"][0]["converged"])
        self.assertTrue(feedback["diagnostics"])
        self.assertNotIn("private", json.dumps(feedback))

    def test_inputs_are_independent_and_invalid_controls_are_rejected(self):
        original = deepcopy((self.measured, self.failed, self.pending))
        self.propose()
        self.assertEqual(original, (self.measured, self.failed, self.pending))
        for options in ({"remaining_evaluations": True}, {"remaining_evaluations": -1},
                        {"feedback_limit": 6}, {"read_current_known": None}):
            with self.assertRaises(ValueError):
                self.propose(**options)


if __name__ == "__main__":
    unittest.main()
