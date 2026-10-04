import io
import json
from copy import deepcopy
from pathlib import Path
import unittest
from unittest.mock import patch
from urllib.error import URLError

from backend.ai.ollama import OllamaClient
from backend.ai.openai_client import OpenAIClient
from backend.ai.anthropic_client import AnthropicClient
from backend.ai.benchmark_client import GridBoundedBenchmarkClient

ROOT = Path(__file__).resolve().parents[1]


class ResponseMetadataIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.reference = json.loads(
            (ROOT / "contracts/examples/pipeline.v1.json").read_text(
                encoding="utf-8"
            )
        )
        self.reference["model"]["hyperparameters"]["max_iter"] = 5000
        self.candidate = deepcopy(self.reference)
        self.candidate["model"]["hyperparameters"]["C"] = 0.1
        self.schema = json.loads(
            (ROOT / "contracts/pipeline.v1.schema.json").read_text(
                encoding="utf-8"
            )
        )

    def clients(self):
        return [
            OllamaClient("requested-local"),
            OpenAIClient("requested-openai", "test-secret"),
            AnthropicClient("requested-anthropic", "test-secret"),
        ]

    def target(self, client):
        return (
            "backend.ai.ollama.urlopen"
            if isinstance(client, OllamaClient)
            else "backend.ai.hosted_common.urlopen"
        )

    def envelope(self, client, text):
        if isinstance(client, OllamaClient):
            return {
                "model": "reported-local",
                "response": text,
                "done": True,
                "done_reason": "stop",
                "prompt_eval_count": 100,
                "eval_count": 20,
            }
        if isinstance(client, OpenAIClient):
            return {
                "model": "reported-openai",
                "id": "test-response",
                "status": "completed",
                "usage": {
                    "input_tokens": 100, "output_tokens": 20,
                    "total_tokens": 120,
                },
                "output": [{
                    "type": "message", "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": text}],
                }],
            }
        return {
            "model": "reported-anthropic",
            "id": "test-message",
            "type": "message",
            "role": "assistant",
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 100, "output_tokens": 20},
            "content": [{"type": "text", "text": text}],
        }

    def respond(self, urlopen, payload):
        urlopen.return_value = io.BytesIO(
            json.dumps(payload).encode("utf-8")
        )

    def test_metadata_reaches_call_record_and_snapshot_is_independent(self):
        for client in self.clients():
            with self.subTest(client=type(client).__name__):
                with patch(self.target(client)) as urlopen:
                    self.respond(
                        urlopen, self.envelope(client, json.dumps(self.candidate))
                    )
                    wrapper = GridBoundedBenchmarkClient(
                        client, self.reference, max_calls=2, max_call_seconds=5,
                    )
                    wrapper.generate("Propose a pipeline", schema=self.schema)
                    metadata = wrapper.calls[0]["provider_response_metadata"]
                    self.assertEqual(metadata["usage_status"], "available")
                    self.assertTrue(
                        metadata["model_reported"].startswith("reported-")
                    )
                    snapshot = client.last_response_metadata
                    snapshot["model_reported"] = "changed"
                    self.assertNotEqual(
                        client.last_response_metadata["model_reported"], "changed"
                    )
                    self.assertNotEqual(metadata["model_reported"], "changed")
                    json.dumps(wrapper.calls, allow_nan=False)

    def test_transport_failure_clears_previous_usage_and_keeps_old_record(self):
        for client in self.clients():
            with self.subTest(client=type(client).__name__):
                with patch(self.target(client)) as urlopen:
                    self.respond(
                        urlopen, self.envelope(client, json.dumps(self.candidate))
                    )
                    wrapper = GridBoundedBenchmarkClient(
                        client, self.reference, max_calls=2, max_call_seconds=5,
                    )
                    wrapper.generate("First", schema=self.schema)
                    first = deepcopy(wrapper.calls[0])
                    urlopen.side_effect = URLError("unavailable")
                    with self.assertRaises(Exception):
                        wrapper.generate("Second", schema=self.schema)
                    self.assertIsNone(client.last_response_metadata)
                    self.assertIsNone(
                        wrapper.calls[1]["provider_response_metadata"]
                    )
                    self.assertEqual(wrapper.calls[0], first)
                    self.assertEqual(wrapper.model_calls, 2)
                    self.assertEqual(urlopen.call_count, 2)

    def test_rejected_proposal_still_records_reported_usage(self):
        for client in self.clients():
            with self.subTest(client=type(client).__name__):
                with patch(self.target(client)) as urlopen:
                    self.respond(urlopen, self.envelope(client, '{"bad": true}'))
                    wrapper = GridBoundedBenchmarkClient(
                        client, self.reference, max_calls=1, max_call_seconds=5,
                    )
                    with self.assertRaises(Exception):
                        wrapper.generate("Propose", schema=self.schema)
                    record = wrapper.calls[0]
                    self.assertEqual(record["status"], "failed_or_rejected")
                    self.assertEqual(
                        record["provider_response_metadata"]["usage_status"],
                        "available",
                    )
                    self.assertEqual(urlopen.call_count, 1)

    def test_budget_block_records_no_response_metadata(self):
        for client in self.clients():
            with self.subTest(client=type(client).__name__):
                with patch(self.target(client)) as urlopen:
                    self.respond(
                        urlopen, self.envelope(client, json.dumps(self.candidate))
                    )
                    wrapper = GridBoundedBenchmarkClient(
                        client, self.reference, max_calls=1, max_call_seconds=5,
                    )
                    wrapper.generate("First", schema=self.schema)
                    with self.assertRaises(Exception):
                        wrapper.generate("Second", schema=self.schema)
                    self.assertFalse(wrapper.calls[1]["model_called"])
                    self.assertIsNone(
                        wrapper.calls[1]["provider_response_metadata"]
                    )
                    self.assertEqual(urlopen.call_count, 1)

    def test_invalid_request_clears_latest_metadata_before_validation(self):
        for client in self.clients():
            with self.subTest(client=type(client).__name__):
                with patch(self.target(client)) as urlopen:
                    self.respond(
                        urlopen, self.envelope(client, json.dumps(self.candidate))
                    )
                    client.generate("First", schema=self.schema)
                    self.assertIsNotNone(client.last_response_metadata)
                    with self.assertRaises(ValueError):
                        client.generate(" ")
                    self.assertIsNone(client.last_response_metadata)
                    self.assertEqual(urlopen.call_count, 1)


if __name__ == "__main__":
    unittest.main()
