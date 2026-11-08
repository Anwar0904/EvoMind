from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import Mock

from backend.ai.candidate_selector import CandidateIDSelector
from backend.evolution.search_space import classification_search_space
from backend.agents.comparison_execution import memory_record_hash
from backend.ml.validation import validate_pipeline


ROOT = Path(__file__).resolve().parents[1]


def choose_first(prompt, *, schema, timeout_seconds):
    data = json.loads(prompt.split("\n", 1)[1])
    return json.dumps({"pool_sha256": data["pool_sha256"],
                       "candidate_id": data["candidates"][0]["candidate_id"]})


class CandidateSelectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        reference = json.loads((ROOT / "contracts/examples/pipeline.v1.json").read_text())
        reference["model"]["hyperparameters"].update(C=1.0, max_iter=5000)
        cls.space = classification_search_space(reference)

    def provider(self):
        client = Mock()
        client.generate.side_effect = choose_first
        return client

    def test_selected_pipeline_is_valid_and_matches_recorded_pool(self):
        result = CandidateIDSelector(self.provider(), self.space).select([])
        self.assertEqual(result["status"], "selected")
        self.assertFalse(validate_pipeline(result["pipeline"]))
        self.assertEqual(result["candidate_id"], memory_record_hash(result["pipeline"]))
        self.assertIn({"candidate_id": result["candidate_id"],
                       "pipeline": result["pipeline"]}, result["pool"]["candidates"])
        self.assertTrue(result["model_called"])
        self.assertEqual(result["model_calls"], 1)
        self.assertEqual(result["remaining_calls"], 1)
        self.assertEqual(len(result["prompt_sha256"]), 64)
        self.assertEqual(len(result["response_sha256"]), 64)

    def test_previous_selections_are_excluded_even_if_caller_omits_them(self):
        selector = CandidateIDSelector(self.provider(), self.space)
        first = selector.select([])
        # Returned data cannot modify the private exclusion snapshot.
        first["pipeline"]["model"]["hyperparameters"].clear()
        second = selector.select([])
        self.assertEqual(second["status"], "selected")
        self.assertNotEqual(first["candidate_id"], second["candidate_id"])
        self.assertNotIn(first["candidate_id"], [
            item["candidate_id"] for item in second["pool"]["candidates"]])

    def test_known_members_are_excluded_and_inputs_remain_independent(self):
        space = deepcopy(self.space)
        known = deepcopy(space["reference_pipelines"])
        original = deepcopy((space, known))
        selector = CandidateIDSelector(self.provider(), space)
        result = selector.select(known)
        self.assertEqual((space, known), original)
        ids = {memory_record_hash(p) for p in known}
        self.assertTrue(ids.isdisjoint(
            item["candidate_id"] for item in result["pool"]["candidates"]))

    def test_exhaustion_starts_no_call(self):
        provider = self.provider()
        result = CandidateIDSelector(provider, self.space).select(self.space["candidates"])
        self.assertEqual(result["status"], "exhausted")
        self.assertEqual(result["model_calls"], 0)
        provider.generate.assert_not_called()

    def test_call_cap_prevents_third_attempt(self):
        provider = self.provider()
        selector = CandidateIDSelector(provider, self.space)
        selector.select([])
        selector.select([])
        result = selector.select([])
        self.assertEqual(result["status"], "call_budget_exhausted")
        self.assertFalse(result["model_called"])
        self.assertEqual(provider.generate.call_count, 2)

    def test_provider_error_consumes_budget_without_retry(self):
        provider = Mock()
        provider.generate.side_effect = TimeoutError("private provider detail")
        selector = CandidateIDSelector(provider, self.space, max_calls=1)
        result = selector.select([])
        self.assertEqual(result["status"], "provider_error")
        self.assertEqual(result["diagnostic"], "provider_exception")
        self.assertEqual(result["remaining_calls"], 0)
        self.assertNotIn("private provider detail", json.dumps(result))
        self.assertEqual(selector.select([])["status"], "call_budget_exhausted")
        self.assertEqual(provider.generate.call_count, 1)

    def test_unknown_and_wrong_pool_responses_are_rejected_locally(self):
        for field, value, diagnostic in (
                ("candidate_id", "invented", "unknown_candidate_id"),
                ("pool_sha256", "stale", "pool_mismatch")):
            def invalid(prompt, *, schema, timeout_seconds):
                answer = json.loads(choose_first(prompt, schema=schema,
                                                timeout_seconds=timeout_seconds))
                answer[field] = value
                return json.dumps(answer)
            provider = Mock()
            provider.generate.side_effect = invalid
            result = CandidateIDSelector(provider, self.space).select([])
            self.assertEqual(result["status"], "rejected")
            self.assertEqual(result["diagnostic"], diagnostic)
            self.assertIsNone(result["pipeline"])
            self.assertEqual(provider.generate.call_count, 1)

    def test_duplicate_keys_markdown_nonfinite_and_invalid_json_are_rejected(self):
        for response in ('{"candidate_id":"a","candidate_id":"b"}',
                         '```json\n{}\n```', '{', '{"candidate_id":NaN}'):
            provider = Mock()
            provider.generate.return_value = response
            result = CandidateIDSelector(provider, self.space).select([])
            self.assertEqual(result["diagnostic"], "invalid_json")
            self.assertEqual(result["status"], "rejected")

    def test_nonobject_extra_fields_and_wrong_types_are_rejected(self):
        for response in ('[]', '{}', 'null',
                         '{"pool_sha256":"x","candidate_id":true}',
                         '{"pool_sha256":"x","candidate_id":"y","pipeline":{}}'):
            provider = Mock()
            provider.generate.return_value = response
            result = CandidateIDSelector(provider, self.space).select([])
            self.assertEqual(result["diagnostic"], "invalid_response_shape")

    def test_response_type_size_and_unicode_are_bounded(self):
        for response, diagnostic in (({}, "response_not_text"),
                                     ("x" * 4097, "response_too_large"),
                                     ("\ud800", "invalid_unicode")):
            provider = Mock()
            provider.generate.return_value = response
            result = CandidateIDSelector(provider, self.space).select([])
            self.assertEqual(result["diagnostic"], diagnostic)
            self.assertEqual(result["status"], "rejected")

    def test_feedback_schema_and_timeout_are_forwarded(self):
        provider = self.provider()
        selector = CandidateIDSelector(provider, self.space, timeout_seconds=7,
                                       pool_limit=3, random_seed=17)
        result = selector.select([], measured_feedback="Validation macro F1: 0.7")
        args, kwargs = provider.generate.call_args
        self.assertIn("Validation macro F1: 0.7", args[0])
        self.assertEqual(kwargs["timeout_seconds"], 7)
        self.assertFalse(kwargs["schema"]["additionalProperties"])
        self.assertEqual(kwargs["schema"]["properties"]["pool_sha256"]["const"],
                         result["pool"]["pool_sha256"])
        self.assertEqual(len(kwargs["schema"]["properties"]["candidate_id"]["enum"]), 3)

    def test_invalid_feedback_and_known_context_start_no_call(self):
        provider = self.provider()
        selector = CandidateIDSelector(provider, self.space)
        for feedback in (None, {}, "x" * 12001):
            with self.assertRaises(ValueError):
                selector.select([], measured_feedback=feedback)
        for known in (None, {}, [{}]):
            with self.assertRaises(ValueError):
                selector.select(known)
        provider.generate.assert_not_called()

    def test_invalid_constructor_controls_are_rejected(self):
        provider = self.provider()
        for name, values in (
                ("max_calls", (True, 0, 11, 1.5)),
                ("timeout_seconds", (True, 0, -1, float("nan"), float("inf"))),
                ("pool_limit", (True, 0, 51)),
                ("random_seed", (True, -1, 2**32))):
            for value in values:
                with self.assertRaises(ValueError):
                    CandidateIDSelector(provider, self.space, **{name: value})
        with self.assertRaises(ValueError):
            CandidateIDSelector(object(), self.space)
        altered = deepcopy(self.space)
        altered["candidates"].pop()
        with self.assertRaises(ValueError):
            CandidateIDSelector(provider, altered)
        provider.generate.assert_not_called()

    def test_same_inputs_make_same_pool_and_prompt(self):
        one, two = self.provider(), self.provider()
        first = CandidateIDSelector(one, self.space).select([])
        second = CandidateIDSelector(two, self.space).select([])
        self.assertEqual(first["pool"], second["pool"])
        self.assertEqual(first["prompt_sha256"], second["prompt_sha256"])
        self.assertEqual(one.generate.call_args, two.generate.call_args)


if __name__ == "__main__":
    unittest.main()
