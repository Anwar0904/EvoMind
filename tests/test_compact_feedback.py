from copy import deepcopy
import json
from pathlib import Path
import unittest

from backend.agents.comparison_execution import memory_record_hash
from backend.evolution.compact_feedback import build_compact_llm_feedback
from backend.evolution.llm_feedback import build_llm_feedback


ROOT = Path(__file__).resolve().parents[1]


class CompactFeedbackTests(unittest.TestCase):
    def setUp(self):
        self.reference = json.loads(
            (ROOT / "contracts/examples/pipeline.v1.json").read_text(
                encoding="utf-8"
            )
        )
        self.reference["model"]["hyperparameters"]["max_iter"] = 5000

    def measured(self, strength, score, *, converged=True, scaler="standard"):
        pipeline = deepcopy(self.reference)
        pipeline["model"]["hyperparameters"]["C"] = strength
        pipeline["preprocessing"]["numeric"]["scaler"] = scaler
        return {
            "pipeline": pipeline,
            "metrics": {"f1_macro": score},
            "converged": converged,
            "warnings": [],
        }

    def reconstruct(self, feedback, identifier):
        configuration = feedback["configurations"][identifier]
        if "pipeline" in configuration:
            return deepcopy(configuration["pipeline"])
        pipeline = deepcopy(feedback["shared_fixed_configuration"])
        pipeline["model"] = deepcopy(configuration["model"])
        pipeline["preprocessing"]["numeric"]["scaler"] = (
            configuration["numeric_scaler"]
        )
        return pipeline

    def test_scores_selection_and_configuration_identity_are_preserved(self):
        measured = [
            self.measured(0.01, 0.4),
            self.measured(0.1, 0.8),
            self.measured(1.0, 0.99, converged=False),
            self.measured(10.0, 0.7),
        ]
        legacy = build_llm_feedback(measured, [], limit=2)
        compact = build_compact_llm_feedback(measured, [], limit=2)
        for group in ("best_converged", "recent_measured"):
            self.assertEqual(
                [entry["f1_macro"] for entry in compact[group]],
                [entry["f1_macro"] for entry in legacy[group]],
            )
            for actual, expected in zip(compact[group], legacy[group]):
                reconstructed = self.reconstruct(compact, actual["pipeline_id"])
                self.assertEqual(
                    memory_record_hash(reconstructed),
                    memory_record_hash(expected["pipeline"]),
                )
                self.assertEqual(actual["converged"], expected["converged"])
        self.assertEqual(compact["measured_count"], 4)
        self.assertNotIn(
            0.99, [entry["f1_macro"] for entry in compact["best_converged"]]
        )

    def test_repeated_configurations_are_stored_once_and_text_is_smaller(self):
        measured = [
            self.measured(strength, 0.5 + index * 0.05)
            for index, strength in enumerate((0.01, 0.1, 1.0, 10.0, 100.0))
        ]
        compact = build_compact_llm_feedback(measured, [])
        legacy = build_llm_feedback(measured, [])
        self.assertEqual(len(compact["configurations"]), 5)
        self.assertLess(
            len(json.dumps(compact, sort_keys=True)),
            len(json.dumps(legacy, sort_keys=True)),
        )

    def test_scaling_hint_requires_observed_nonconvergence_warning(self):
        entry = self.measured(10.0, 0.8, converged=False, scaler="none")
        identifier = memory_record_hash(entry["pipeline"])
        self.assertEqual(build_compact_llm_feedback([entry], [])["diagnostics"], {})
        entry["warnings"] = [{
            "category": "ConvergenceWarning",
            "message": "private-warning-text",
        }]
        feedback = build_compact_llm_feedback([entry], [])
        self.assertIn("standard scaling", feedback["diagnostics"][identifier]["hint"])
        self.assertNotIn("private-warning-text", json.dumps(feedback))
        entry["converged"] = True
        self.assertEqual(build_compact_llm_feedback([entry], [])["diagnostics"], {})

    def test_failures_preserve_counts_and_known_types_without_raw_messages(self):
        failed = [{
            "pipeline": deepcopy(self.reference),
            "error_type": "TimeoutError",
            "error": "private-error-content",
            "code": "private-code-content",
        }]
        feedback = build_compact_llm_feedback([], failed)
        self.assertEqual(feedback["failed_count"], 1)
        self.assertEqual(feedback["recent_failures"][0]["error_type"], "TimeoutError")
        serialized = json.dumps(feedback)
        self.assertNotIn("private-error-content", serialized)
        self.assertNotIn("private-code-content", serialized)
        failed[0]["error_type"] = "UnknownProviderSpecificError"
        self.assertEqual(
            build_compact_llm_feedback([], failed)["recent_failures"][0]["error_type"],
            "other",
        )

    def test_outputs_and_inputs_are_independent(self):
        measured = [self.measured(1.0, 0.8)]
        original = deepcopy(measured)
        feedback = build_compact_llm_feedback(measured, [])
        identifier = memory_record_hash(measured[0]["pipeline"])
        feedback["configurations"][identifier]["model"]["hyperparameters"]["C"] = 999
        self.assertEqual(measured, original)
        fresh = build_compact_llm_feedback(measured, [])
        self.assertEqual(
            fresh["configurations"][identifier]["model"]["hyperparameters"]["C"], 1.0
        )

    def test_empty_feedback_is_finite_and_deterministic(self):
        first = build_compact_llm_feedback([], [])
        self.assertEqual(first, build_compact_llm_feedback([], []))
        self.assertEqual(first["configurations"], {})
        self.assertEqual(first["best_converged"], [])
        self.assertIsNone(first["shared_fixed_configuration"])
        json.dumps(first, allow_nan=False)

    def test_invalid_scores_status_and_limits_are_rejected(self):
        for score in (True, -0.1, 1.1, float("nan"), float("inf")):
            with self.subTest(score=score):
                with self.assertRaises(ValueError):
                    build_compact_llm_feedback([self.measured(1.0, score)], [])
        entry = self.measured(1.0, 0.8)
        entry["converged"] = "yes"
        with self.assertRaises(ValueError):
            build_compact_llm_feedback([entry], [])
        for limit in (True, 0, 21):
            with self.subTest(limit=limit):
                with self.assertRaises(ValueError):
                    build_compact_llm_feedback([], [], limit=limit)

    def test_group_limits_preserve_total_counts(self):
        measured = [self.measured(index + 1.0, 0.5) for index in range(25)]
        failed = [
            {"pipeline": deepcopy(self.reference), "error_type": "ValueError"}
            for _ in range(8)
        ]
        feedback = build_compact_llm_feedback(measured, failed, limit=2)
        self.assertEqual(feedback["measured_count"], 25)
        self.assertEqual(feedback["failed_count"], 8)
        for group in ("best_converged", "recent_measured", "recent_failures"):
            self.assertEqual(len(feedback[group]), 2)


if __name__ == "__main__":
    unittest.main()
