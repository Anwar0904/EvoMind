import io
import json
import unittest
from copy import deepcopy
from unittest.mock import patch

from backend.ai.ollama import (
    OllamaClient,
    describe_ollama_configuration,
)


class OllamaGenerationOptionsTests(unittest.TestCase):
    @patch("backend.ai.ollama.urlopen")
    def test_options_and_schema_reach_request(self, urlopen):
        urlopen.return_value = io.BytesIO(b'{"response": "{}"}')
        options = {
            "temperature": 0,
            "seed": 17,
            "num_predict": 512,
            "num_ctx": 4096,
        }
        original = deepcopy(options)
        schema = {"type": "object"}

        answer = OllamaClient(
            model="example-model",
            generation_options=options,
        ).generate("Return JSON", schema=schema)

        payload = json.loads(urlopen.call_args.args[0].data)
        self.assertEqual(answer, "{}")
        self.assertEqual(payload["options"], original)
        self.assertEqual(payload["format"], schema)
        self.assertEqual(options, original)

    @patch("backend.ai.ollama.urlopen")
    def test_unspecified_options_preserve_existing_payload(self, urlopen):
        urlopen.return_value = io.BytesIO(b'{"response": "ok"}')

        OllamaClient(model="example-model").generate("Hello")

        payload = json.loads(urlopen.call_args.args[0].data)
        self.assertNotIn("options", payload)

    @patch("backend.ai.ollama.urlopen")
    def test_invalid_options_start_no_request(self, urlopen):
        invalid = [
            [],
            {"unknown_option": 1},
            {"temperature": True},
            {"temperature": -0.1},
            {"temperature": 2.1},
            {"temperature": float("nan")},
            {"temperature": float("inf")},
            {"seed": True},
            {"seed": -1},
            {"seed": 2**32},
            {"seed": 1.5},
            {"num_predict": True},
            {"num_predict": 0},
            {"num_predict": 8193},
            {"num_ctx": True},
            {"num_ctx": 255},
            {"num_ctx": 32769},
        ]
        for options in invalid:
            with self.subTest(options=options):
                client = OllamaClient(
                    model="example-model",
                    generation_options=options,
                )
                with self.assertRaises(ValueError):
                    client.generate("Hello")

        urlopen.assert_not_called()

    @patch("backend.ai.ollama.urlopen")
    def test_policy_boundaries_are_accepted(self, urlopen):
        examples = [
            {
                "temperature": 0,
                "seed": 0,
                "num_predict": 1,
                "num_ctx": 256,
            },
            {
                "temperature": 2,
                "seed": 2**32 - 1,
                "num_predict": 8192,
                "num_ctx": 32768,
            },
        ]
        for options in examples:
            with self.subTest(options=options):
                urlopen.return_value = io.BytesIO(b'{"response": "ok"}')
                client = OllamaClient(
                    model="example-model",
                    generation_options=options,
                )
                self.assertEqual(client.generate("Hello"), "ok")

    def test_configuration_snapshot_is_independent(self):
        options = {"temperature": 0, "seed": 17}
        client = OllamaClient(
            model="example-model",
            timeout_seconds=30,
            generation_options=options,
        )

        snapshot = describe_ollama_configuration(client)

        self.assertEqual(snapshot["provider"], "ollama")
        self.assertEqual(snapshot["model_requested"], "example-model")
        self.assertEqual(snapshot["timeout_seconds"], 30)
        self.assertEqual(
            snapshot["generation_options_requested"], options
        )
        self.assertEqual(
            snapshot["unspecified_options"],
            "provider_or_model_defaults",
        )
        self.assertFalse(snapshot["stream"])
        snapshot["generation_options_requested"]["seed"] = 99
        self.assertEqual(client.generation_options["seed"], 17)
        json.dumps(snapshot, allow_nan=False)

    def test_configuration_marks_unspecified_settings(self):
        snapshot = describe_ollama_configuration(
            OllamaClient(model="example-model")
        )
        self.assertIsNone(snapshot["generation_options_requested"])
        self.assertEqual(
            snapshot["unspecified_options"],
            "provider_or_model_defaults",
        )

    def test_invalid_configuration_is_rejected(self):
        with self.assertRaises(ValueError):
            describe_ollama_configuration(object())

        for model in ("", "   ", None):
            with self.subTest(model=model):
                with self.assertRaises(ValueError):
                    describe_ollama_configuration(
                        OllamaClient(model=model)
                    )

        for timeout in (0, -1, True, "3", float("nan"), float("inf")):
            with self.subTest(timeout=timeout):
                with self.assertRaises(ValueError):
                    describe_ollama_configuration(
                        OllamaClient(
                            model="example-model",
                            timeout_seconds=timeout,
                        )
                    )


if __name__ == "__main__":
    unittest.main()
