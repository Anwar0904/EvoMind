from copy import deepcopy
import inspect
import json
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from jsonschema import Draft202012Validator
import pandas as pd

from backend.evolution.llm_feedback import (
    build_llm_feedback, NoveltyConstrainedClient,
)
from backend.evolution.llm_offspring import generate_llm_offspring
import backend.evolution.search as search


ROOT = Path(__file__).resolve().parents[1]


class LLMFeedbackTests(unittest.TestCase):
    def setUp(self):
        self.reference = json.loads(
            (ROOT / "contracts/examples/pipeline.v1.json").read_text(
                encoding="utf-8"
            )
        )
        self.schema = json.loads(
            (ROOT / "contracts/pipeline.v1.schema.json").read_text(
                encoding="utf-8"
            )
        )
        self.provider = Mock()
        self.provider.generate.return_value = json.dumps(self.reference)

    def pipeline(self, strength):
        result = deepcopy(self.reference)
        result["model"]["hyperparameters"]["C"] = strength
        return result

    def measurement(self, strength, score, converged=True):
        return {
            "pipeline": self.pipeline(strength),
            "metrics": {"accuracy": score, "f1_macro": score},
            "converged": converged,
        }

    def test_best_feedback_excludes_nonconverged_scores(self):
        measured = [
            self.measurement(0.1, 0.5),
            self.measurement(1, 0.9),
            self.measurement(10, 0.99, False),
            self.measurement(100, 0.7),
        ]
        feedback = build_llm_feedback(measured, [], limit=2)
        self.assertEqual(
            [entry["f1_macro"] for entry in feedback["best_converged"]],
            [0.9, 0.7],
        )
        self.assertFalse(feedback["recent_measured"][0]["converged"])
        self.assertEqual(feedback["measured_count"], 4)

    def test_recent_failure_evidence_is_bounded(self):
        failed = [
            {"pipeline": self.pipeline(value), "error_type": "TimeoutError"}
            for value in (0.1, 1, 10)
        ]
        feedback = build_llm_feedback([], failed, limit=2)
        self.assertEqual(feedback["failed_count"], 3)
        self.assertEqual(len(feedback["recent_failures"]), 2)
        self.assertEqual(
            feedback["recent_failures"][0]["error_type"], "TimeoutError"
        )

    def test_history_counts_are_complete_while_prompt_records_are_bounded(self):
        measured = [
            self.measurement(index + 1, 0.5) for index in range(25)
        ]
        feedback = build_llm_feedback(measured, [])
        self.assertEqual(feedback["measured_count"], 25)
        self.assertEqual(len(feedback["best_converged"]), 5)
        self.assertEqual(len(feedback["recent_measured"]), 5)

    def test_feedback_does_not_share_input_pipelines(self):
        measured = [self.measurement(1, 0.7)]
        original = deepcopy(measured)
        feedback = build_llm_feedback(measured, [])
        feedback["best_converged"][0]["pipeline"]["model"][
            "hyperparameters"
        ]["C"] = 999
        self.assertEqual(measured, original)
        self.assertEqual(
            feedback["recent_measured"][0]["pipeline"], self.reference
        )

    def test_nonfinite_feedback_is_rejected(self):
        with self.assertRaises(ValueError):
            build_llm_feedback(
                [self.measurement(1, float("nan"))], []
            )

    def test_exclusion_schema_rejects_known_pipeline_without_mutating_inputs(self):
        original = deepcopy(self.schema)
        client = NoveltyConstrainedClient(self.provider, [self.reference])
        client.generate("Propose", schema=self.schema)
        sent = self.provider.generate.call_args.kwargs["schema"]
        Draft202012Validator.check_schema(sent)
        self.assertTrue(list(
            Draft202012Validator(sent).iter_errors(self.reference)
        ))
        self.assertFalse(list(
            Draft202012Validator(sent).iter_errors(self.pipeline(10))
        ))
        self.assertEqual(self.schema, original)
        self.assertIn(
            "Recent known configurations:",
            self.provider.generate.call_args.args[0],
        )

    def test_default_timeout_is_preserved_and_explicit_timeout_is_forwarded(self):
        client = NoveltyConstrainedClient(self.provider, [self.reference])
        client.generate("First", schema=self.schema)
        self.assertNotIn(
            "timeout_seconds", self.provider.generate.call_args.kwargs
        )
        client.generate("Second", schema=self.schema, timeout_seconds=7)
        self.assertEqual(
            self.provider.generate.call_args.kwargs["timeout_seconds"], 7
        )

    def test_cached_duplicate_is_skipped_even_if_provider_ignores_schema(self):
        cached = self.pipeline(10)
        self.provider.generate.return_value = json.dumps(cached)
        result = generate_llm_offspring(
            self.provider, [self.reference], "Improve validation macro F1",
            excluded_pipelines=[cached],
        )
        self.assertEqual(result["candidates"], [])
        self.assertEqual(result["attempts"][0]["status"], "skipped_duplicate")
        sent = self.provider.generate.call_args.kwargs["schema"]
        self.assertTrue(list(Draft202012Validator(sent).iter_errors(cached)))

    def test_new_proposal_is_excluded_for_later_parent_in_same_call(self):
        candidate = self.pipeline(10)
        self.provider.generate.return_value = json.dumps(candidate)
        result = generate_llm_offspring(
            self.provider, [self.reference, self.pipeline(0.1)],
            "Improve validation macro F1",
        )
        self.assertEqual(len(result["candidates"]), 1)
        self.assertEqual(
            [attempt["status"] for attempt in result["attempts"]],
            ["proposed", "skipped_duplicate"],
        )
        sent = self.provider.generate.call_args.kwargs["schema"]
        self.assertTrue(list(
            Draft202012Validator(sent).iter_errors(candidate)
        ))

    def test_real_search_forwards_cache_and_measured_feedback(self):
        functions = [
            function for _, function in inspect.getmembers(search, inspect.isfunction)
            if function.__module__ == search.__name__
            and "initial_parents" in inspect.signature(function).parameters
            and "offspring_per_parent" in inspect.signature(function).parameters
        ]
        self.assertEqual(len(functions), 1)
        self.provider.generate.return_value = json.dumps(self.pipeline(10))
        X = pd.DataFrame({"value": [1, 3, 2, 4, 5, 7, 6, 8]})
        y = pd.Series([0, 1] * 4, name="target")
        with patch.object(
            search, "generate_llm_offspring",
            wraps=generate_llm_offspring,
        ) as proposals:
            result = functions[0](
                [self.reference], X, y,
                offspring_per_parent=1, survivor_count=1,
                max_generations=2, max_evaluations=5,
                numeric_columns=["value"], categorical_columns=[],
                validation_fraction=0.5, random_seed=17,
                timeout_seconds=10, llm_client=self.provider,
            )
        self.assertEqual(proposals.call_count, 2)
        first = proposals.call_args_list[0]
        self.assertGreater(len(first.kwargs["excluded_pipelines"]), 1)
        self.assertIn(self.reference, first.kwargs["excluded_pipelines"])
        second = proposals.call_args_list[1]
        self.assertTrue(second.kwargs["excluded_pipelines"])
        self.assertIn("best_converged", second.args[2])
        self.assertIn("recent_failures", second.args[2])
        duplicate_events = 0
        for generation in result["history"]:
            attempts = [
                attempt for attempt in generation.get("llm_attempts", [])
                if "pipeline" in attempt
            ]
            events = [
                event for event in generation.get("lineage", [])
                if event.get("operator") == "llm"
            ]
            self.assertEqual(len(attempts), len(events))
            for attempt, event in zip(attempts, events):
                if attempt["status"] == "skipped_duplicate":
                    duplicate_events += 1
                    self.assertEqual(event["status"], "skipped_duplicate")
        self.assertGreater(duplicate_events, 0)



if __name__ == "__main__":
    unittest.main()
