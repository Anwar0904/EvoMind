import io
import json
import unittest
from copy import deepcopy
from dataclasses import replace
from unittest.mock import patch
from urllib.error import HTTPError, URLError

from backend.ai.openai_client import OpenAIClient
from backend.ai.anthropic_client import AnthropicClient
from backend.ai.hosted_common import HostedProviderError


class HostedProviderTests(unittest.TestCase):
    def setUp(self):
        self.clients = [
            OpenAIClient(model="test-openai", api_key="test-secret"),
            AnthropicClient(model="test-anthropic", api_key="test-secret"),
        ]
        self.schema = {
            "type": "object",
            "properties": {"value": {"type": "integer"}},
            "required": ["value"],
            "additionalProperties": False,
        }
        patcher = patch("backend.ai.hosted_common.urlopen")
        self.urlopen = patcher.start()
        self.addCleanup(patcher.stop)

    def response(self, client, text='{"value": 1}'):
        if isinstance(client, OpenAIClient):
            return {
                "status": "completed",
                "error": None,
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

    def respond(self, payload):
        self.urlopen.return_value = io.BytesIO(
            json.dumps(payload).encode("utf-8")
        )

    def test_valid_json_is_returned_unchanged_for_both_providers(self):
        for client in self.clients:
            with self.subTest(provider=type(client).__name__):
                self.respond(self.response(client))
                original = deepcopy(self.schema)
                answer = client.generate("Return a value", schema=self.schema)
                self.assertEqual(answer, '{"value": 1}')
                self.assertEqual(self.schema, original)

    def test_openai_request_has_authentication_and_bounded_output(self):
        client = replace(self.clients[0], max_output_tokens=512)
        self.respond(self.response(client))
        client.generate("Hello")
        request = self.urlopen.call_args.args[0]
        payload = json.loads(request.data)
        self.assertEqual(request.full_url, "https://api.openai.com/v1/responses")
        self.assertEqual(request.get_method(), "POST")
        self.assertEqual(
            request.get_header("Authorization"), "Bearer test-secret"
        )
        self.assertEqual(payload["model"], "test-openai")
        self.assertEqual(payload["input"], "Hello")
        self.assertEqual(payload["max_output_tokens"], 512)
        self.assertFalse(payload["store"])
        self.assertFalse(payload["stream"])
        self.assertNotIn("tools", payload)

    def test_anthropic_request_has_authentication_version_and_token_cap(self):
        client = replace(self.clients[1], max_output_tokens=512)
        self.respond(self.response(client))
        client.generate("Hello")
        request = self.urlopen.call_args.args[0]
        headers = {key.lower(): value for key, value in request.header_items()}
        payload = json.loads(request.data)
        self.assertEqual(
            request.full_url, "https://api.anthropic.com/v1/messages"
        )
        self.assertEqual(headers["x-api-key"], "test-secret")
        self.assertEqual(headers["anthropic-version"], "2023-06-01")
        self.assertEqual(payload["max_tokens"], 512)
        self.assertEqual(
            payload["messages"], [{"role": "user", "content": "Hello"}]
        )
        self.assertFalse(payload["stream"])
        self.assertNotIn("tools", payload)

    def test_schema_constraints_reach_prompt(self):
        for client in self.clients:
            with self.subTest(provider=type(client).__name__):
                self.respond(self.response(client))
                client.generate("Return a value", schema=self.schema)
                payload = json.loads(self.urlopen.call_args.args[0].data)
                prompt = (
                    payload["input"] if isinstance(client, OpenAIClient)
                    else payload["messages"][0]["content"]
                )
                self.assertIn("Return only JSON", prompt)
                self.assertIn(json.dumps(self.schema), prompt)

    def test_timeout_override_only_shortens_configured_limit(self):
        for client in self.clients:
            client = replace(client, timeout_seconds=5)
            for override, expected in ((None, 5), (2, 2), (30, 5)):
                with self.subTest(client=type(client).__name__, override=override):
                    self.respond(self.response(client))
                    client.generate("Hello", timeout_seconds=override)
                    self.assertEqual(
                        self.urlopen.call_args.kwargs["timeout"], expected
                    )

    def test_invalid_controls_start_no_request(self):
        for client in self.clients:
            invalid = [
                replace(client, model=""),
                replace(client, api_key=""),
                replace(client, api_key="secret\nvalue"),
                replace(client, timeout_seconds=True),
                replace(client, timeout_seconds=float("nan")),
                replace(client, max_output_tokens=True),
                replace(client, max_output_tokens=0),
                replace(client, max_output_tokens=8193),
            ]
            for candidate in invalid:
                with self.subTest(client=type(client).__name__):
                    with self.assertRaises(ValueError):
                        candidate.generate("Hello")
            for timeout in (0, -1, True, "5", float("inf")):
                with self.assertRaises(ValueError):
                    client.generate("Hello", timeout_seconds=timeout)
            with self.assertRaises(ValueError):
                client.generate("  ")
        self.urlopen.assert_not_called()

    def test_invalid_schema_starts_no_request(self):
        for client in self.clients:
            for schema in ([], {"type": "not-a-json-type"}, {"const": float("nan")}):
                with self.subTest(client=type(client).__name__, schema=schema):
                    with self.assertRaises(ValueError):
                        client.generate("Hello", schema=schema)
        self.urlopen.assert_not_called()

    def test_malformed_or_schema_invalid_answers_are_rejected(self):
        answers = (
            "not JSON",
            '{"value": "wrong"}',
            '{"value": 1, "extra": true}',
            '{"value": NaN}',
            "",
        )
        for client in self.clients:
            for answer in answers:
                with self.subTest(client=type(client).__name__, answer=answer):
                    self.respond(self.response(client, answer))
                    with self.assertRaises(HostedProviderError):
                        client.generate("Hello", schema=self.schema)

    def test_full_schema_novelty_exclusion_is_enforced_locally(self):
        schema = deepcopy(self.schema)
        schema["allOf"] = [{"not": {"enum": [{"value": 1}]}}]
        for client in self.clients:
            self.respond(self.response(client))
            with self.assertRaises(HostedProviderError):
                client.generate("Hello", schema=schema)
            self.respond(self.response(client, '{"value": 2}'))
            self.assertEqual(
                client.generate("Hello", schema=schema), '{"value": 2}'
            )

    def test_incomplete_or_refused_openai_response_is_rejected(self):
        client = self.clients[0]
        incomplete = self.response(client)
        incomplete["status"] = "incomplete"
        refused = self.response(client)
        refused["output"][0]["content"] = [
            {"type": "refusal", "refusal": "Unavailable"}
        ]
        tool = self.response(client)
        tool["output"] = [{"type": "function_call"}]
        for payload in (incomplete, refused, tool):
            self.respond(payload)
            with self.assertRaises(HostedProviderError):
                client.generate("Hello")

    def test_truncated_or_tool_anthropic_response_is_rejected(self):
        client = self.clients[1]
        for reason in ("max_tokens", "tool_use", "refusal", None):
            payload = self.response(client)
            payload["stop_reason"] = reason
            self.respond(payload)
            with self.assertRaises(HostedProviderError):
                client.generate("Hello")
        payload = self.response(client)
        payload["content"] = [{"type": "tool_use"}]
        self.respond(payload)
        with self.assertRaises(HostedProviderError):
            client.generate("Hello")

    def test_transport_failure_is_sanitized_and_not_retried(self):
        for client in self.clients:
            for error in (
                URLError("test-secret private provider detail"),
                HTTPError(
                    "https://example.invalid", 429,
                    "test-secret private provider detail", {}, None,
                ),
            ):
                self.urlopen.reset_mock()
                self.urlopen.side_effect = error
                with self.assertRaises(HostedProviderError) as caught:
                    client.generate("Hello")
                self.assertNotIn("test-secret", str(caught.exception))
                self.assertNotIn("private provider detail", str(caught.exception))
                self.assertTrue(caught.exception.__suppress_context__)
                self.assertEqual(self.urlopen.call_count, 1)
        self.urlopen.side_effect = None

    def test_timeout_remains_explicit_and_is_not_retried(self):
        self.urlopen.side_effect = TimeoutError("test-secret")
        with self.assertRaises(TimeoutError) as caught:
            self.clients[0].generate("Hello")
        self.assertNotIn("test-secret", str(caught.exception))
        self.assertEqual(self.urlopen.call_count, 1)

    def test_malformed_provider_envelope_is_rejected(self):
        for client in self.clients:
            self.respond([])
            with self.assertRaises(HostedProviderError):
                client.generate("Hello")
            self.respond({})
            with self.assertRaises(HostedProviderError):
                client.generate("Hello")
            self.urlopen.return_value = io.BytesIO(b"not JSON")
            with self.assertRaises(HostedProviderError):
                client.generate("Hello")

    def test_client_repr_excludes_api_key(self):
        for client in self.clients:
            self.assertNotIn("test-secret", repr(client))


if __name__ == "__main__":
    unittest.main()
