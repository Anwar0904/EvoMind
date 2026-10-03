from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import Mock

from backend.ai.benchmark_client import (
    GridBoundedBenchmarkClient, LLMCallBudgetExceeded,
)


ROOT = Path(__file__).resolve().parents[1]


class BenchmarkClientTests(unittest.TestCase):
    def setUp(self):
        self.reference = json.loads(
            (ROOT / "contracts/examples/pipeline.v1.json").read_text(
                encoding="utf-8"
            )
        )
        self.reference["model"]["hyperparameters"]["max_iter"] = 5000
        self.schema = json.loads(
            (ROOT / "contracts/pipeline.v1.schema.json").read_text(
                encoding="utf-8"
            )
        )
        self.response = json.dumps(self.reference)
        self.provider = Mock()
        self.provider.generate.return_value = self.response

    def client(self, **options):
        return GridBoundedBenchmarkClient(
            self.provider, self.reference, **options
        )

    def test_valid_response_is_returned_unchanged_and_metered(self):
        client = self.client()
        response = client.generate("Propose a pipeline", schema=self.schema)
        self.assertEqual(response, self.response)
        self.assertEqual(client.model_calls, 1)
        self.assertEqual(client.calls[0]["status"], "valid_grid_proposal")
        self.assertTrue(client.calls[0]["model_called"])
        self.assertGreaterEqual(client.calls[0]["duration_seconds"], 0)
        self.assertEqual(len(client.calls[0]["response_sha256"]), 64)

    def test_response_schema_fixes_iterations_and_bounds_strength(self):
        original = deepcopy(self.schema)
        client = self.client()
        client.generate("Propose a pipeline", schema=self.schema)
        call = self.provider.generate.call_args
        model = call.kwargs["schema"]["properties"]["model"]
        self.assertEqual(model["properties"]["name"]["const"],
                         "logistic_regression")
        parameters = model["properties"]["hyperparameters"]["properties"]
        self.assertEqual(parameters["max_iter"]["const"], 5000)
        self.assertEqual(parameters["C"]["enum"], [0.01, 0.1, 1.0, 10.0, 100.0])
        self.assertIn("max_iter=5000", call.args[0])
        self.assertEqual(self.schema, original)

    def test_off_grid_strength_is_rejected_after_consuming_call(self):
        proposal = deepcopy(self.reference)
        proposal["model"]["hyperparameters"]["C"] = 0.3
        self.provider.generate.return_value = json.dumps(proposal)
        client = self.client()
        with self.assertRaisesRegex(ValueError, "outside"):
            client.generate("Propose a pipeline", schema=self.schema)
        self.assertEqual(client.model_calls, 1)
        self.assertEqual(client.calls[0]["status"], "failed_or_rejected")

    def test_changed_iteration_limit_is_rejected(self):
        proposal = deepcopy(self.reference)
        proposal["model"]["hyperparameters"]["max_iter"] = 6000
        self.provider.generate.return_value = json.dumps(proposal)
        with self.assertRaisesRegex(ValueError, "outside"):
            self.client().generate("Propose a pipeline", schema=self.schema)

    def test_call_cap_prevents_additional_provider_calls(self):
        client = self.client(max_calls=1)
        client.generate("First", schema=self.schema)
        with self.assertRaises(LLMCallBudgetExceeded):
            client.generate("Second", schema=self.schema)
        self.assertEqual(self.provider.generate.call_count, 1)
        self.assertEqual(client.model_calls, 1)
        self.assertFalse(client.calls[1]["model_called"])
        self.assertEqual(client.calls[1]["status"], "call_budget_exhausted")

    def test_timeout_is_capped_by_both_controls(self):
        client = self.client(max_call_seconds=100)
        client.generate("First", schema=self.schema, timeout_seconds=25)
        self.assertEqual(
            self.provider.generate.call_args.kwargs["timeout_seconds"], 25
        )
        client.generate("Second", schema=self.schema, timeout_seconds=200)
        self.assertEqual(
            self.provider.generate.call_args.kwargs["timeout_seconds"], 100
        )

    def test_provider_failure_is_visible_and_consumes_call(self):
        self.provider.generate.side_effect = TimeoutError("provider timeout")
        client = self.client()
        with self.assertRaises(TimeoutError):
            client.generate("Propose a pipeline", schema=self.schema)
        self.assertEqual(client.model_calls, 1)
        self.assertEqual(client.calls[0]["error_type"], "TimeoutError")
        self.assertIsNone(client.calls[0]["response_sha256"])

    def test_invalid_json_and_nonstring_responses_are_recorded(self):
        for response in ("not JSON", None, "[]"):
            with self.subTest(response=response):
                self.provider.generate.return_value = response
                client = self.client()
                with self.assertRaises((ValueError, TypeError)):
                    client.generate("Propose a pipeline", schema=self.schema)
                self.assertEqual(client.model_calls, 1)
                self.assertEqual(client.calls[0]["status"], "failed_or_rejected")

    def test_invalid_request_starts_no_provider_call(self):
        client = self.client()
        for prompt, schema, timeout in (
            ("", self.schema, None),
            ("valid", None, None),
            ("valid", self.schema, True),
            ("valid", self.schema, float("inf")),
            ("valid", self.schema, 0),
        ):
            with self.subTest(timeout=timeout, prompt=prompt):
                with self.assertRaises(ValueError):
                    client.generate(prompt, schema=schema,
                                    timeout_seconds=timeout)
        self.provider.generate.assert_not_called()
        self.assertEqual(client.model_calls, 0)

    def test_invalid_constructor_controls_are_rejected(self):
        for options in (
            {"max_calls": True}, {"max_calls": 0}, {"max_calls": 11},
            {"max_call_seconds": 0}, {"max_call_seconds": float("inf")},
        ):
            with self.subTest(options=options):
                with self.assertRaises(ValueError):
                    self.client(**options)

    def test_reference_is_copied_and_valid_off_grid_value_is_supported(self):
        self.reference["model"]["hyperparameters"]["C"] = 0.3
        client = self.client()
        self.reference["model"]["hyperparameters"]["C"] = 999
        proposal = deepcopy(client.reference)
        self.provider.generate.return_value = json.dumps(proposal)
        client.generate("Propose a pipeline", schema=self.schema)
        self.assertIn(0.3, client.strengths)
        self.assertEqual(client.reference["model"]["hyperparameters"]["C"], 0.3)


    def test_exhausted_grid_starts_no_provider_call_or_consumes_call_budget(self):
        from backend.ai.benchmark_client import LLMSearchSpaceExhausted
        from backend.evolution.random_search import random_search_candidates

        schema = deepcopy(self.schema)
        schema.setdefault("allOf", []).append({
            "not": {
                "enum": random_search_candidates(self.reference, random_seed=0)
            }
        })
        client = self.client(max_calls=1)
        with self.assertRaises(LLMSearchSpaceExhausted):
            client.generate("No unseen candidates", schema=schema)
        self.provider.generate.assert_not_called()
        self.assertEqual(client.model_calls, 0)
        self.assertEqual(client.calls[0]["status"], "search_space_exhausted")

        client.generate("Available candidates", schema=self.schema)
        self.assertEqual(client.model_calls, 1)
        self.assertEqual(self.provider.generate.call_count, 1)

    def test_one_remaining_grid_candidate_can_still_be_proposed(self):
        from backend.evolution.random_search import random_search_candidates

        candidates = random_search_candidates(self.reference, random_seed=0)
        remaining = candidates[-1]
        schema = deepcopy(self.schema)
        schema.setdefault("allOf", []).append({
            "not": {"enum": candidates[:-1]}
        })
        original = deepcopy(schema)
        self.provider.generate.return_value = json.dumps(remaining)
        client = self.client()
        response = client.generate("One unseen candidate", schema=schema)
        self.assertEqual(json.loads(response), remaining)
        self.assertEqual(client.model_calls, 1)
        self.assertEqual(schema, original)

    def test_offspring_stops_when_call_budget_is_consumed(self):
        from copy import deepcopy
        from backend.evolution.llm_offspring import generate_llm_offspring

        candidate = deepcopy(self.reference)
        candidate["model"]["hyperparameters"]["C"] = 10.0
        self.provider.generate.return_value = json.dumps(candidate)
        client = self.client(max_calls=1)

        result = generate_llm_offspring(
            client, [self.reference, deepcopy(self.reference)],
            "Improve validation macro F1",
        )
        self.assertEqual(self.provider.generate.call_count, 1)
        self.assertEqual(client.remaining_calls, 0)
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(len(result["attempts"]), 1)
        self.assertEqual(result["attempts"][0]["status"], "proposed")
        self.assertTrue(result["call_budget_exhausted"])
        self.assertEqual(result["unattempted_count"], 1)

    def test_exhausted_budget_starts_no_offspring_request(self):
        from backend.evolution.llm_offspring import generate_llm_offspring

        client = self.client(max_calls=1)
        client.generate("Consume budget", schema=self.schema)
        result = generate_llm_offspring(
            client, [self.reference], "Improve validation macro F1",
        )
        self.assertEqual(self.provider.generate.call_count, 1)
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(result["attempts"], [])
        self.assertEqual(result["candidates"], [])
        self.assertTrue(result["call_budget_exhausted"])
        self.assertEqual(result["unattempted_count"], 1)



if __name__ == "__main__":
    unittest.main()
