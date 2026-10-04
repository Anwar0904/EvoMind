import unittest
from unittest.mock import patch

from backend.ai.factory import create_llm_client
from backend.ai.ollama import OllamaClient
from backend.ai.openai_client import OpenAIClient
from backend.ai.anthropic_client import AnthropicClient


class LLMFactoryTests(unittest.TestCase):
    def test_ollama_requires_no_hosted_credentials(self):
        client = create_llm_client(
            "ollama", "test-local",
            generation_options={"temperature": 0, "seed": 17},
            credentials={},
        )
        self.assertIsInstance(client, OllamaClient)
        self.assertEqual(client.generation_options["seed"], 17)

    @patch("backend.ai.hosted_common.urlopen")
    def test_hosted_construction_is_validated_without_network(self, urlopen):
        for provider, key_name, client_type in (
            ("openai", "OPENAI_API_KEY", OpenAIClient),
            ("anthropic", "ANTHROPIC_API_KEY", AnthropicClient),
        ):
            with self.subTest(provider=provider):
                client = create_llm_client(
                    provider, "test-model",
                    timeout_seconds=30, max_output_tokens=512,
                    credentials={key_name: "test-secret"},
                )
                self.assertIsInstance(client, client_type)
                self.assertEqual(client.max_output_tokens, 512)
                self.assertEqual(client.timeout_seconds, 30)
                self.assertNotIn("test-secret", repr(client))
        urlopen.assert_not_called()

    def test_missing_credentials_identify_variable_without_secret(self):
        for provider, key_name in (
            ("openai", "OPENAI_API_KEY"),
            ("anthropic", "ANTHROPIC_API_KEY"),
        ):
            with self.assertRaisesRegex(ValueError, key_name):
                create_llm_client(provider, "test-model", credentials={})

    def test_named_environment_variable_is_used(self):
        with patch.dict(
            "os.environ", {"OPENAI_API_KEY": "test-secret"}, clear=True
        ):
            client = create_llm_client("openai", "test-model")
        self.assertIsInstance(client, OpenAIClient)

    def test_cross_provider_options_are_rejected(self):
        with self.assertRaises(ValueError):
            create_llm_client(
                "ollama", "test-local", max_output_tokens=512
            )
        for provider in ("openai", "anthropic"):
            with self.assertRaises(ValueError):
                create_llm_client(
                    provider, "test-model",
                    generation_options={"seed": 17},
                    credentials={},
                )

    def test_invalid_provider_and_controls_are_rejected(self):
        for provider in ("unknown", None, []):
            with self.assertRaises(ValueError):
                create_llm_client(provider, "test-model", credentials={})
        for overrides in (
            {"model": ""},
            {"timeout_seconds": True},
            {"max_output_tokens": 0},
            {"max_output_tokens": True},
        ):
            arguments = {
                "provider": "openai",
                "model": "test-model",
                "credentials": {"OPENAI_API_KEY": "test-secret"},
            }
            arguments.update(overrides)
            with self.assertRaises(ValueError):
                create_llm_client(**arguments)


if __name__ == "__main__":
    unittest.main()
