import json
import unittest
from unittest.mock import patch

from backend.ai.openai_client import OpenAIClient
from backend.ai.anthropic_client import AnthropicClient
from backend.ai.ollama import OllamaClient
from backend.ai.llm_provenance import collect_provider_runtime_provenance


class ProviderProvenanceTests(unittest.TestCase):
    @patch("backend.ai.llm_provenance.current_search_environment", return_value={})
    @patch("backend.ai.llm_provenance.collect_code_provenance", return_value={})
    @patch("backend.ai.hosted_common.urlopen")
    def test_hosted_snapshot_excludes_keys_and_observes_no_model(
        self, urlopen, code, environment
    ):
        for client, provider in (
            (OpenAIClient("test-openai", "test-secret"), "openai"),
            (AnthropicClient("test-anthropic", "test-secret"), "anthropic"),
        ):
            with self.subTest(provider=provider):
                report = collect_provider_runtime_provenance(client)
                self.assertEqual(report["configuration"]["provider"], provider)
                self.assertEqual(
                    report["configuration"]["max_output_tokens_requested"], 1024
                )
                self.assertEqual(
                    report["configuration"]["schema_enforcement"],
                    "prompt_json_schema_and_local_validation",
                )
                self.assertEqual(
                    report["model_identity"]["status"], "not_observed"
                )
                self.assertIsNone(report["model_identity"]["digest"])
                self.assertNotIn("test-secret", json.dumps(report, allow_nan=False))
        urlopen.assert_not_called()

    @patch("backend.ai.llm_provenance.collect_llm_runtime_provenance")
    def test_ollama_delegates_to_existing_metadata_collector(self, collector):
        collector.return_value = {"configuration": {}}
        client = OllamaClient("test-local")
        report = collect_provider_runtime_provenance(
            client, metadata_timeout_seconds=2
        )
        collector.assert_called_once_with(client, metadata_timeout_seconds=2)
        self.assertEqual(
            report["configuration"]["schema_enforcement"], "ollama_native_format"
        )

    @patch("backend.ai.hosted_common.urlopen")
    def test_unsupported_or_invalid_client_starts_no_request(self, urlopen):
        with self.assertRaises(ValueError):
            collect_provider_runtime_provenance(object())
        with self.assertRaises(ValueError):
            collect_provider_runtime_provenance(OpenAIClient("", "test-secret"))
        urlopen.assert_not_called()


if __name__ == "__main__":
    unittest.main()
