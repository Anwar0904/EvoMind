import io
import json
import unittest
from unittest.mock import patch
from urllib.error import URLError

from backend.ai.ollama import OllamaClient, OllamaError


class OllamaClientTests(unittest.TestCase):
    @patch("backend.ai.ollama.urlopen")
    def test_generate_sends_prompt_and_returns_response(self, mock_urlopen):
        mock_urlopen.return_value.__enter__.return_value = io.BytesIO(
            b'{"response": "Try logistic regression."}'
        )

        answer = OllamaClient(model="example-model").generate("Suggest a model")

        self.assertEqual(answer, "Try logistic regression.")
        request = mock_urlopen.call_args.args[0]
        self.assertEqual(request.full_url, "http://127.0.0.1:11434/api/generate")
        self.assertEqual(
            json.loads(request.data),
            {
                "model": "example-model",
                "prompt": "Suggest a model",
                "stream": False,
            },
        )

    @patch("backend.ai.ollama.urlopen")
    def test_generate_sends_optional_schema(self, mock_urlopen):
        mock_urlopen.return_value.__enter__.return_value = io.BytesIO(
            b'{"response": "{}"}'
        )
        schema = {"type": "object", "additionalProperties": False}

        OllamaClient(model="example-model").generate(
            "Return JSON", schema=schema
        )

        request = mock_urlopen.call_args.args[0]
        self.assertEqual(json.loads(request.data)["format"], schema)

    @patch("backend.ai.ollama.urlopen", side_effect=URLError("unavailable"))
    def test_connection_failure_has_clear_error(self, mock_urlopen):
        with self.assertRaises(OllamaError):
            OllamaClient(model="example-model").generate("Suggest a model")

    @patch("backend.ai.ollama.urlopen")
    def test_missing_response_is_rejected(self, mock_urlopen):
        mock_urlopen.return_value.__enter__.return_value = io.BytesIO(b"{}")
        with self.assertRaises(OllamaError):
            OllamaClient(model="example-model").generate("Suggest a model")

    def test_empty_prompt_is_rejected(self):
        with self.assertRaises(ValueError):
            OllamaClient(model="example-model").generate("  ")


if __name__ == "__main__":
    unittest.main()
