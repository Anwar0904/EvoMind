import json
import unittest
from copy import deepcopy

from backend.ai.response_metadata import collect_response_metadata


class ResponseMetadataTests(unittest.TestCase):
    def test_openai_preserves_reported_counts_and_model(self):
        report = collect_response_metadata("openai", {
            "model": "reported-model",
            "id": "response-id",
            "status": "completed",
            "usage": {
                "input_tokens": 100, "output_tokens": 20, "total_tokens": 120,
                "input_tokens_details": {"cached_tokens": 40},
                "output_tokens_details": {"reasoning_tokens": 5},
            },
        })
        self.assertEqual(report["model_reported"], "reported-model")
        self.assertEqual(report["response_id"], "response-id")
        self.assertEqual(report["usage_status"], "available")
        self.assertEqual(report["token_usage"]["total_tokens"], 120)
        self.assertEqual(
            report["token_usage"]["input_tokens_details.cached_tokens"], 40
        )
        self.assertIsNone(report["dollar_cost"])

    def test_anthropic_keeps_cache_categories_separate(self):
        report = collect_response_metadata("anthropic", {
            "usage": {
                "input_tokens": 100, "output_tokens": 20,
                "cache_creation_input_tokens": 30,
                "cache_read_input_tokens": 40,
            },
        })
        self.assertEqual(report["usage_status"], "available")
        self.assertEqual(report["token_usage"]["input_tokens"], 100)
        self.assertEqual(report["token_usage"]["cache_read_input_tokens"], 40)
        self.assertNotIn("total_tokens", report["token_usage"])

    def test_ollama_preserves_counts_and_nanosecond_units(self):
        report = collect_response_metadata("ollama", {
            "model": "local-model", "prompt_eval_count": 100, "eval_count": 20,
            "total_duration": 123456789, "done_reason": "stop",
        })
        self.assertEqual(report["usage_status"], "available")
        self.assertEqual(report["token_usage"]["eval_count"], 20)
        self.assertEqual(
            report["provider_duration_nanoseconds"]["total_duration"],
            123456789,
        )

    def test_missing_usage_is_unknown_and_zero_is_valid(self):
        for provider in ("ollama", "openai", "anthropic"):
            report = collect_response_metadata(provider, {})
            self.assertEqual(report["usage_status"], "unavailable")
            self.assertTrue(
                all(value is None for value in report["token_usage"].values())
            )
        report = collect_response_metadata("openai", {
            "usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
        })
        self.assertEqual(report["usage_status"], "available")

    def test_partial_usage_does_not_invent_total(self):
        report = collect_response_metadata("openai", {
            "usage": {"input_tokens": 10, "output_tokens": 5},
        })
        self.assertEqual(report["usage_status"], "partial")
        self.assertIsNone(report["token_usage"]["total_tokens"])

    def test_invalid_counts_are_flagged_without_copying_raw_values(self):
        for value in (True, -1, 1.5, "10", float("nan"), float("inf")):
            with self.subTest(value=value):
                report = collect_response_metadata("openai", {
                    "usage": {"input_tokens": value},
                })
                self.assertEqual(report["usage_status"], "invalid")
                self.assertIsNone(report["token_usage"]["input_tokens"])
                self.assertIn("input_tokens", report["invalid_token_fields"])
                json.dumps(report, allow_nan=False)
        report = collect_response_metadata("openai", {"usage": []})
        self.assertEqual(report["usage_status"], "invalid")

    def test_outputs_are_independent_and_exclude_response_text(self):
        source = {
            "model": "reported-model",
            "usage": {"input_tokens": 10, "output_tokens": 5},
            "response": "private response text",
            "prompt": "private prompt",
        }
        original = deepcopy(source)
        report = collect_response_metadata("openai", source)
        report["token_usage"]["input_tokens"] = 99
        self.assertEqual(source, original)
        serialized = json.dumps(report)
        self.assertNotIn("private response text", serialized)
        self.assertNotIn("private prompt", serialized)

    def test_unknown_provider_and_nonobject_response_are_rejected(self):
        with self.assertRaises(ValueError):
            collect_response_metadata("unknown", {})
        with self.assertRaises(ValueError):
            collect_response_metadata("openai", [])


if __name__ == "__main__":
    unittest.main()
