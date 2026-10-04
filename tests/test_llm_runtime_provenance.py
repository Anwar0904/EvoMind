import io
import json
import unittest
from copy import deepcopy
from dataclasses import replace
from unittest.mock import patch
from urllib.error import URLError

from backend.ai.ollama import OllamaClient
from backend.ai.llm_provenance import collect_llm_runtime_provenance


class LLMRuntimeProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.client = OllamaClient(
            model="example-model:latest",
            timeout_seconds=30,
            generation_options={"temperature": 0, "seed": 17},
        )
        self.code = {
            "code_commit": "test-commit",
            "working_tree_dirty": True,
        }
        self.environment = {
            "python": "test-version",
            "packages": {"scikit-learn": "test-version"},
        }
        self.payload = {
            "models": [{
                "name": "example-model:latest",
                "model": "example-model:latest",
                "digest": "a" * 64,
                "details": {
                    "format": "gguf",
                    "family": "example",
                    "parameter_size": "3B",
                    "quantization_level": "Q4_K_M",
                },
            }],
        }
        for name, value in (
            ("collect_code_provenance", self.code),
            ("current_search_environment", self.environment),
        ):
            patcher = patch(
                "backend.ai.llm_provenance." + name,
                side_effect=lambda value=value: deepcopy(value),
            )
            patcher.start()
            self.addCleanup(patcher.stop)

        patcher = patch("backend.ai.llm_provenance.urlopen")
        self.urlopen = patcher.start()
        self.addCleanup(patcher.stop)

    def respond(self, payload):
        self.urlopen.return_value = io.BytesIO(
            json.dumps(payload).encode("utf-8")
        )

    def test_identity_settings_code_and_environment_are_recorded(self):
        self.respond(self.payload)

        report = collect_llm_runtime_provenance(self.client)

        self.assertEqual(report["model_identity"]["status"], "available")
        self.assertEqual(report["model_identity"]["digest"], "a" * 64)
        self.assertEqual(
            report["model_identity"]["details"]["quantization_level"],
            "Q4_K_M",
        )
        self.assertEqual(
            report["configuration"]["generation_options_requested"],
            {"temperature": 0, "seed": 17},
        )
        self.assertEqual(report["code"], self.code)
        self.assertEqual(report["environment"], self.environment)
        self.assertIsNone(report["metadata_error_type"])
        self.assertTrue(report["collected_at"])
        json.dumps(report, allow_nan=False)

        request = self.urlopen.call_args.args[0]
        self.assertEqual(request.get_method(), "GET")
        self.assertEqual(
            request.full_url, "http://127.0.0.1:11434/api/tags"
        )
        self.assertIsNone(request.data)
        self.assertEqual(self.urlopen.call_count, 1)

    def test_untagged_name_matches_latest_without_changing_request(self):
        self.client = replace(self.client, model="example-model")
        self.respond(self.payload)

        report = collect_llm_runtime_provenance(self.client)

        self.assertEqual(report["model_identity"]["status"], "available")
        self.assertEqual(
            report["configuration"]["model_requested"], "example-model"
        )
        self.assertEqual(
            report["model_identity"]["model_name"],
            "example-model:latest",
        )

    def test_missing_model_does_not_borrow_another_digest(self):
        payload = deepcopy(self.payload)
        payload["models"][0]["name"] = "different-model:latest"
        payload["models"][0]["model"] = "different-model:latest"
        self.respond(payload)

        report = collect_llm_runtime_provenance(self.client)

        self.assertEqual(
            report["model_identity"]["status"], "model_not_found"
        )
        self.assertIsNone(report["model_identity"]["digest"])
        self.assertIsNone(report["metadata_error_type"])

    def test_unavailable_provider_keeps_local_provenance(self):
        self.urlopen.side_effect = URLError("private connection detail")

        report = collect_llm_runtime_provenance(self.client)

        self.assertEqual(report["model_identity"]["status"], "unavailable")
        self.assertIsNone(report["model_identity"]["digest"])
        self.assertEqual(report["metadata_error_type"], "URLError")
        self.assertEqual(report["code"], self.code)
        self.assertNotIn("private connection detail", json.dumps(report))

    def test_timeout_is_reported_without_retry(self):
        self.urlopen.side_effect = TimeoutError("timed out")

        report = collect_llm_runtime_provenance(self.client)

        self.assertEqual(report["metadata_error_type"], "TimeoutError")
        self.assertEqual(self.urlopen.call_count, 1)
        self.assertIsNone(report["model_identity"]["digest"])

    def test_invalid_json_has_no_fabricated_identity(self):
        self.urlopen.return_value = io.BytesIO(b"not JSON")

        report = collect_llm_runtime_provenance(self.client)

        self.assertEqual(
            report["model_identity"]["status"], "invalid_metadata"
        )
        self.assertIsNone(report["model_identity"]["digest"])

    def test_invalid_or_ambiguous_metadata_is_rejected(self):
        bad_digest = deepcopy(self.payload)
        bad_digest["models"][0]["digest"] = "not-a-digest"
        bad_details = deepcopy(self.payload)
        bad_details["models"][0]["details"]["family"] = 123
        ambiguous = deepcopy(self.payload)
        ambiguous["models"].append(deepcopy(ambiguous["models"][0]))

        for payload in (
            [],
            {},
            {"models": "invalid"},
            {"models": [None]},
            bad_digest,
            bad_details,
            ambiguous,
        ):
            with self.subTest(payload=payload):
                self.respond(payload)
                report = collect_llm_runtime_provenance(self.client)
                self.assertEqual(
                    report["model_identity"]["status"], "invalid_metadata"
                )
                self.assertIsNone(report["model_identity"]["digest"])

    def test_timeout_is_capped_by_client_and_metadata_controls(self):
        self.client = replace(self.client, timeout_seconds=2)
        self.respond(self.payload)
        report = collect_llm_runtime_provenance(
            self.client, metadata_timeout_seconds=5
        )
        self.assertEqual(self.urlopen.call_args.kwargs["timeout"], 2)
        self.assertEqual(report["metadata_timeout_seconds"], 2)

        self.respond(self.payload)
        report = collect_llm_runtime_provenance(
            self.client, metadata_timeout_seconds=1
        )
        self.assertEqual(self.urlopen.call_args.kwargs["timeout"], 1)
        self.assertEqual(report["metadata_timeout_seconds"], 1)

    def test_invalid_controls_start_no_metadata_request(self):
        for timeout in (0, -1, True, "5", float("nan"), float("inf")):
            with self.subTest(timeout=timeout):
                with self.assertRaises(ValueError):
                    collect_llm_runtime_provenance(
                        self.client, metadata_timeout_seconds=timeout
                    )
        with self.assertRaises(ValueError):
            collect_llm_runtime_provenance(object())
        self.urlopen.assert_not_called()

    def test_report_and_configuration_are_independent(self):
        self.respond(self.payload)
        first = collect_llm_runtime_provenance(self.client)
        first["configuration"]["generation_options_requested"]["seed"] = 99
        first["code"]["code_commit"] = "changed"
        first["environment"]["packages"]["scikit-learn"] = "changed"

        self.respond(self.payload)
        second = collect_llm_runtime_provenance(self.client)

        self.assertEqual(self.client.generation_options["seed"], 17)
        self.assertEqual(second["code"], self.code)
        self.assertEqual(second["environment"], self.environment)
        self.assertEqual(
            second["configuration"]["generation_options_requested"]["seed"],
            17,
        )


if __name__ == "__main__":
    unittest.main()
