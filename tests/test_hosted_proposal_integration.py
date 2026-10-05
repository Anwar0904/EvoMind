import io
import json
from copy import deepcopy
from pathlib import Path
import unittest
from unittest.mock import patch

from backend.ai.openai_client import OpenAIClient
from backend.ai.anthropic_client import AnthropicClient
from backend.ai.benchmark_client import GridBoundedBenchmarkClient
from backend.evolution.llm_offspring import generate_llm_offspring

ROOT = Path(__file__).resolve().parents[1]


class HostedProposalIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.reference = json.loads(
            (ROOT / "contracts/examples/pipeline.v1.json").read_text(
                encoding="utf-8"
            )
        )
        self.reference["model"]["hyperparameters"]["max_iter"] = 5000
        self.candidate = deepcopy(self.reference)
        self.candidate["model"]["hyperparameters"]["C"] = 0.1

    def envelope(self, provider, candidate):
        text = json.dumps(candidate)
        if isinstance(provider, OpenAIClient):
            return {
                "status": "completed",
                "output": [{
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": text}],
                }],
            }
        return {
            "type": "message",
            "role": "assistant",
            "stop_reason": "end_turn",
            "content": [{"type": "text", "text": text}],
        }

    @patch("backend.ai.hosted_common.urlopen")
    def test_both_adapters_produce_valid_offspring_with_one_call_cap(self, urlopen):
        for provider in (
            OpenAIClient("test-openai", "test-secret"),
            AnthropicClient("test-anthropic", "test-secret"),
        ):
            with self.subTest(provider=type(provider).__name__):
                urlopen.reset_mock()
                urlopen.return_value = io.BytesIO(json.dumps(
                    self.envelope(provider, self.candidate)
                ).encode("utf-8"))
                client = GridBoundedBenchmarkClient(
                    provider, self.reference,
                    max_calls=1, max_call_seconds=5,
                )
                original = deepcopy(self.reference)
                result = generate_llm_offspring(
                    client, [self.reference, self.reference],
                    "Improve validation macro F1.",
                )
                self.assertEqual(result["candidates"], [self.candidate])
                self.assertEqual(result["attempts"][0]["status"], "proposed")
                self.assertEqual(client.model_calls, 1)
                self.assertEqual(client.remaining_calls, 0)
                self.assertEqual(urlopen.call_count, 1)
                self.assertEqual(self.reference, original)
                again = generate_llm_offspring(
                    client, [self.reference], "Improve validation macro F1."
                )
                self.assertEqual(again["candidates"], [])
                self.assertEqual(again["attempts"], [])
                self.assertEqual(urlopen.call_count, 1)

    @patch("backend.ai.hosted_common.urlopen")
    def test_cached_proposal_is_rejected_and_consumes_one_actual_call(self, urlopen):
        for provider in (
            OpenAIClient("test-openai", "test-secret"),
            AnthropicClient("test-anthropic", "test-secret"),
        ):
            with self.subTest(provider=type(provider).__name__):
                urlopen.reset_mock()
                urlopen.return_value = io.BytesIO(json.dumps(
                    self.envelope(provider, self.candidate)
                ).encode("utf-8"))
                client = GridBoundedBenchmarkClient(
                    provider, self.reference,
                    max_calls=1, max_call_seconds=5,
                )
                result = generate_llm_offspring(
                    client, [self.reference], "Improve validation macro F1.",
                    excluded_pipelines=[self.candidate],
                )
                self.assertEqual(result["candidates"], [])
                self.assertEqual(result["attempts"][0]["status"], "failed")
                self.assertEqual(client.model_calls, 1)
                self.assertEqual(urlopen.call_count, 1)


if __name__ == "__main__":
    unittest.main()
