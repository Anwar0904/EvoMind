from copy import deepcopy
import json
import unittest
from unittest.mock import Mock

from backend.evolution.llm_feedback import NoveltyConstrainedClient
from backend.evolution.llm_offspring import generate_llm_offspring
from backend.evolution.lineage import validate_generation_lineage

import test_feedback_guidance_integration as fixture


class CompactFeedbackIntegrationTests(unittest.TestCase):
    def owner(self):
        owner = fixture.FeedbackGuidanceIntegrationTests()
        owner.setUp()
        return owner

    def test_compact_format_reaches_provider_and_records_search_and_state(self):
        owner = self.owner()
        states = []
        result = owner.search(
            llm_feedback_format="compact", on_checkpoint=states.append,
        )
        self.assertEqual(result["llm_feedback_format"], "compact")
        self.assertEqual(len(owner.provider_calls), 1)
        prompt = owner.provider_calls[0]["prompt"]
        self.assertIn("compact_measured_feedback_v1", prompt)
        self.assertIn('"measured_count": 2', prompt)
        self.assertNotIn("Recent known configurations:", prompt)
        self.assertIn("response schema excludes the full known set", prompt)
        self.assertTrue(states)
        for state in states:
            self.assertEqual(state["llm_feedback_format"], "compact")
        for generation in result["history"]:
            self.assertEqual(generation["llm_feedback_format"], "compact")
            validate_generation_lineage(generation)

    def test_compact_prompt_is_shorter_in_controlled_search_fixture(self):
        legacy_owner = self.owner()
        legacy = legacy_owner.search()
        compact_owner = self.owner()
        compact = compact_owner.search(llm_feedback_format="compact")
        self.assertLess(
            len(compact_owner.provider_calls[0]["prompt"]),
            len(legacy_owner.provider_calls[0]["prompt"]),
        )
        self.assertEqual(compact["total_evaluations"], legacy["total_evaluations"])
        self.assertEqual(compact["best_pipeline"], legacy["best_pipeline"])
        self.assertEqual(
            compact_owner.evaluated, legacy_owner.evaluated
        )

    def test_legacy_format_preserves_existing_prompt_and_output_shape(self):
        owner = self.owner()
        states = []
        result = owner.search(on_checkpoint=states.append)
        self.assertNotIn("llm_feedback_format", result)
        self.assertIn(
            "Recent known configurations:", owner.provider_calls[0]["prompt"]
        )
        self.assertNotIn(
            "compact_measured_feedback_v1", owner.provider_calls[0]["prompt"]
        )
        for generation in result["history"]:
            self.assertNotIn("llm_feedback_format", generation)
        for state in states:
            self.assertNotIn("llm_feedback_format", state)

    def test_full_exclusion_schema_is_identical_in_both_formats(self):
        owner = self.owner()
        known = []
        for index in range(25):
            pipeline = deepcopy(owner.reference)
            pipeline["model"]["hyperparameters"]["C"] = index + 1.0
            known.append(pipeline)
        schema = {"type": "object"}
        original_known = deepcopy(known)
        submitted = []
        for feedback_format in ("legacy", "compact"):
            provider = Mock()
            provider.generate.return_value = "{}"
            wrapper = NoveltyConstrainedClient(
                provider, known, feedback_format=feedback_format,
            )
            wrapper.generate("Propose", schema=schema, timeout_seconds=7)
            call = provider.generate.call_args
            submitted.append(call.kwargs["schema"])
            self.assertEqual(call.kwargs["timeout_seconds"], 7)
            self.assertEqual(
                call.kwargs["schema"]["allOf"][-1]["not"]["enum"], known
            )
        self.assertEqual(submitted[0], submitted[1])
        self.assertEqual(schema, {"type": "object"})
        self.assertEqual(known, original_known)

    def test_invalid_or_clientless_format_starts_no_search(self):
        for options in (
            {"llm_feedback_format": "unknown"},
            {"llm_feedback_format": True},
            {"llm_feedback_format": "compact", "llm_client": None},
        ):
            with self.subTest(options=options):
                owner = self.owner()
                with self.assertRaises(ValueError):
                    owner.search(**options)
                self.assertEqual(owner.provider_calls, [])
                self.assertEqual(owner.evaluated, [])

    def test_invalid_offspring_format_starts_no_provider_call(self):
        owner = self.owner()
        provider = Mock()
        with self.assertRaises(ValueError):
            generate_llm_offspring(
                provider, [owner.reference], "Improve macro F1",
                feedback_format="unknown",
            )
        provider.generate.assert_not_called()

    def test_empty_measurements_can_use_compact_format_with_legacy_scheduling(self):
        owner = self.owner()
        result = owner.search(
            llm_scheduling="legacy", llm_feedback_format="compact",
        )
        self.assertEqual(result["llm_feedback_format"], "compact")
        self.assertEqual(owner.provider_calls[0]["evaluations_seen"], 0)
        self.assertIn(
            '"measured_count": 0', owner.provider_calls[0]["prompt"]
        )
        self.assertNotIn("llm_scheduling", result)


if __name__ == "__main__":
    unittest.main()
