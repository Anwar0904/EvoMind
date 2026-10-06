from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import Mock

from jsonschema import Draft202012Validator

from backend.ai.benchmark_client import (
    GridBoundedBenchmarkClient, LLMCallBudgetExceeded,
)
from backend.evolution.llm_feedback import (
    NoveltyConstrainedClient, build_compact_novelty_context,
)
from backend.evolution.search_space import classification_search_space


ROOT = Path(__file__).resolve().parents[1]


class CompactNoveltyContextTests(unittest.TestCase):
    def setUp(self):
        self.reference = json.loads(
            (ROOT / "contracts/examples/pipeline.v1.json").read_text(
                encoding="utf-8"
            )
        )
        self.reference["model"]["hyperparameters"].update(
            C=1.0, max_iter=5000
        )
        self.schema = json.loads(
            (ROOT / "contracts/pipeline.v1.schema.json").read_text(
                encoding="utf-8"
            )
        )
        self.space = classification_search_space(self.reference)

    def known(self, count):
        result = []
        for index in range(count):
            pipeline = deepcopy(self.reference)
            pipeline["model"]["hyperparameters"]["C"] = float(index + 1)
            result.append(pipeline)
        return result

    def reconstruct(self, context):
        result = []
        for entry in context["configurations"]:
            if "pipeline" in entry:
                result.append(deepcopy(entry["pipeline"]))
            else:
                pipeline = deepcopy(context["shared_fixed_configuration"])
                pipeline["model"] = deepcopy(entry["model"])
                pipeline["preprocessing"]["numeric"]["scaler"] = (
                    entry["numeric_scaler"]
                )
                result.append(pipeline)
        return result

    def test_both_families_reconstruct_with_exact_settings(self):
        known = deepcopy(self.space["reference_pipelines"])
        known[1]["preprocessing"]["numeric"]["scaler"] = "none"
        context = build_compact_novelty_context(known)
        self.assertEqual(self.reconstruct(context), known)
        self.assertEqual(context["known_count"], 2)
        self.assertEqual(context["shown_count"], 2)
        self.assertEqual(context["omitted_count"], 0)
        self.assertIsNotNone(context["shared_fixed_configuration"])
        json.dumps(context, allow_nan=False)

    def test_recent_limit_preserves_order_and_accounts_for_omissions(self):
        known = self.known(25)
        context = build_compact_novelty_context(known)
        self.assertEqual(self.reconstruct(context), known[-20:])
        self.assertEqual(context["known_count"], 25)
        self.assertEqual(context["shown_count"], 20)
        self.assertEqual(context["omitted_count"], 5)
        short = build_compact_novelty_context(known, limit=2)
        self.assertEqual(self.reconstruct(short), known[-2:])
        self.assertEqual(short["omitted_count"], 23)

    def test_snapshots_are_independent_and_deterministic(self):
        known = self.known(3)
        before = deepcopy(known)
        first = build_compact_novelty_context(known)
        second = build_compact_novelty_context(known)
        self.assertEqual(first, second)
        first["configurations"][0]["model"]["hyperparameters"]["C"] = 999
        self.assertEqual(known, before)
        self.assertEqual(self.reconstruct(second), before)

    def test_empty_and_invalid_inputs(self):
        context = build_compact_novelty_context([])
        self.assertEqual(context["configurations"], [])
        self.assertEqual(context["known_count"], 0)
        self.assertEqual(context["omitted_count"], 0)
        for limit in (True, 0, 21, 1.5):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                build_compact_novelty_context([], limit=limit)
        for known in (None, {}, [None], [{"model": {}}]):
            with self.subTest(known=known), self.assertRaises(ValueError):
                build_compact_novelty_context(known)

    def test_prompt_context_keeps_full_exclusions_and_timeout(self):
        known = self.known(25)
        provider = Mock()
        provider.generate.return_value = "response"
        schema_before = deepcopy(self.schema)
        known_before = deepcopy(known)
        wrapper = NoveltyConstrainedClient(
            provider, known, feedback_format="compact"
        )
        self.assertEqual(
            wrapper.generate("Objective", schema=self.schema,
                             timeout_seconds=7),
            "response",
        )
        call = provider.generate.call_args
        submitted = call.args[0]
        self.assertIn("Do not copy a listed combination", submitted)
        self.assertIn("different numeric spelling", submitted)
        self.assertIn("Return one complete pipeline JSON", submitted)
        marker = chr(10) + "Known configuration context: "
        context = json.loads(submitted.split(marker, 1)[1])
        self.assertEqual(self.reconstruct(context), known[-20:])
        self.assertEqual(
            call.kwargs["schema"]["allOf"][-1]["not"]["enum"], known
        )
        self.assertEqual(call.kwargs["timeout_seconds"], 7)
        validator = Draft202012Validator(call.kwargs["schema"])
        self.assertFalse(validator.is_valid(known[0]))
        self.assertFalse(validator.is_valid(known[-1]))
        self.assertEqual(self.schema, schema_before)
        self.assertEqual(known, known_before)
        self.assertEqual(provider.generate.call_count, 1)

    def test_duplicate_remains_rejected_and_call_cap_prevents_retry(self):
        provider = Mock()
        provider.last_response_metadata = None
        provider.generate.return_value = json.dumps(self.reference)
        bounded = GridBoundedBenchmarkClient(
            provider, self.reference, max_calls=1, search_space=self.space
        )
        wrapper = NoveltyConstrainedClient(
            bounded, [self.reference], feedback_format="compact"
        )
        with self.assertRaises(ValueError):
            wrapper.generate("Objective", schema=self.schema)
        self.assertEqual(
            bounded.calls[0]["request_schema_diagnostics"]["errors"][0]
            ["category"],
            "excluded_known_configuration",
        )
        with self.assertRaises(LLMCallBudgetExceeded):
            wrapper.generate("Objective", schema=self.schema)
        self.assertEqual(provider.generate.call_count, 1)
        self.assertEqual(bounded.model_calls, 1)


if __name__ == "__main__":
    unittest.main()
