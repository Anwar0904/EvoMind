import io
import unittest
from unittest.mock import patch

from backend.ai.ollama import OllamaClient


class OllamaTimeoutTests(unittest.TestCase):
    @patch("backend.ai.ollama.urlopen")
    def test_request_override_shortens_timeout(self, urlopen):
        urlopen.return_value = io.BytesIO(b'{"response": "ok"}')
        client = OllamaClient(model="example-model", timeout_seconds=60)

        self.assertEqual(
            client.generate("Hello", timeout_seconds=3), "ok"
        )
        self.assertEqual(urlopen.call_args.kwargs["timeout"], 3)

    @patch("backend.ai.ollama.urlopen")
    def test_override_cannot_extend_configured_timeout(self, urlopen):
        urlopen.return_value = io.BytesIO(b'{"response": "ok"}')
        client = OllamaClient(model="example-model", timeout_seconds=5)

        client.generate("Hello", timeout_seconds=30)

        self.assertEqual(urlopen.call_args.kwargs["timeout"], 5)

    @patch("backend.ai.ollama.urlopen")
    def test_no_override_preserves_configured_timeout(self, urlopen):
        urlopen.return_value = io.BytesIO(b'{"response": "ok"}')
        client = OllamaClient(model="example-model", timeout_seconds=12)

        client.generate("Hello")

        self.assertEqual(urlopen.call_args.kwargs["timeout"], 12)

    @patch("backend.ai.ollama.urlopen")
    def test_invalid_override_is_rejected_before_request(self, urlopen):
        client = OllamaClient(model="example-model")
        for timeout in (0, -1, True, "3", float("nan"), float("inf")):
            with self.subTest(timeout=timeout):
                with self.assertRaises(ValueError):
                    client.generate("Hello", timeout_seconds=timeout)

        urlopen.assert_not_called()

    @patch("backend.ai.ollama.urlopen")
    def test_invalid_configured_timeout_is_rejected(self, urlopen):
        for timeout in (0, -1, True, "3", float("nan"), float("inf")):
            with self.subTest(timeout=timeout):
                client = OllamaClient(
                    model="example-model", timeout_seconds=timeout
                )
                with self.assertRaises(ValueError):
                    client.generate("Hello")

        urlopen.assert_not_called()


if __name__ == "__main__":
    unittest.main()
