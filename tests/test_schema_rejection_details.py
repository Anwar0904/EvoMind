from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import Mock

from jsonschema import Draft202012Validator

from backend.ai.benchmark_client import (
    GridBoundedBenchmarkClient,
    _request_schema_diagnostics,
)
from backend.evolution.search_space import classification_search_space


ROOT = Path(__file__).resolve().parents[1]


class SchemaRejectionDetailTests(unittest.TestCase):
    def setUp(self):
        self.reference = json.loads(
            (ROOT / "contracts/examples/pipeline.v1.json").read_text(
                encoding="utf-8"
            )
        )
        self.reference["model"]["hyperparameters"].update(
            C=1.0, max_iter=5000
        )
        self.schema = json.loads(
            (ROOT / "contracts/pipeline.v1.schema.json").read_text(
                encoding="utf-8"
            )
        )
        self.space = classification_search_space(self.reference)

    def reject(self, candidate, schema, *, mixed=True):
        provider = Mock()
        provider.last_response_metadata = None
        provider.generate.return_value = json.dumps(candidate)
        client = GridBoundedBenchmarkClient(
            provider, self.reference,
            search_space=self.space if mixed else None,
        )
        before = deepcopy((candidate, schema))
        with self.assertRaises(ValueError):
            client.generate("Propose", schema=schema)
        self.assertEqual((candidate, schema), before)
        self.assertEqual(provider.generate.call_count, 1)
        self.assertEqual(client.model_calls, 1)
        record = client.calls[0]
        self.assertEqual(
            record["rejection_reason"], "request_schema_violation"
        )
        json.dumps(record, allow_nan=False)
        return record

    def test_known_configuration_exclusion_is_identified_in_both_modes(self):
        schema = deepcopy(self.schema)
        schema.setdefault("allOf", []).append({
            "not": {"enum": [deepcopy(self.reference)]}
        })
        for mixed in (False, True):
            with self.subTest(mixed=mixed):
                record = self.reject(self.reference, schema, mixed=mixed)
                details = record["request_schema_diagnostics"]
                self.assertEqual(details["errors"], [{
                    "category": "excluded_known_configuration",
                    "keyword": "not",
                    "instance_path": [],
                }])
                self.assertFalse(details["truncated"])

    def test_equivalent_numeric_duplicate_is_still_identified(self):
        schema = deepcopy(self.schema)
        schema.setdefault("allOf", []).append({
            "not": {"enum": [deepcopy(self.reference)]}
        })
        candidate = deepcopy(self.reference)
        candidate["model"]["hyperparameters"]["C"] = 1
        record = self.reject(candidate, schema)
        self.assertEqual(
            record["request_schema_diagnostics"]["errors"][0]["category"],
            "excluded_known_configuration",
        )

    def test_parameter_constraint_records_path_without_values(self):
        schema = deepcopy(self.schema)
        schema.setdefault("allOf", []).append({
            "properties": {
                "model": {
                    "properties": {
                        "hyperparameters": {
                            "properties": {"C": {"const": 0.1}}
                        }
                    }
                }
            }
        })
        record = self.reject(self.reference, schema)
        self.assertEqual(
            record["request_schema_diagnostics"]["errors"], [{
                "category": "schema_constraint",
                "keyword": "const",
                "instance_path": ["model", "hyperparameters", "C"],
            }],
        )
        details = json.dumps(record["request_schema_diagnostics"])
        self.assertNotIn("0.1", details)
        self.assertNotIn("message", details)

    def test_sensitive_schema_names_and_messages_are_not_recorded(self):
        private_name = "private-schema-field-do-not-store"
        schema = deepcopy(self.schema)
        schema.setdefault("allOf", []).append({
            "required": [private_name]
        })
        required_details = _request_schema_diagnostics(
            Draft202012Validator(schema), self.reference, self.reference
        )
        self.assertEqual(
            required_details["errors"][0]["keyword"], "required"
        )
        self.assertNotIn(private_name, json.dumps(required_details))

        diagnostics = _request_schema_diagnostics(
            Draft202012Validator({
                "properties": {private_name: {"const": "private-value"}}
            }),
            {private_name: "private-response"},
            {private_name: "private-response"},
        )
        self.assertEqual(
            diagnostics["errors"][0]["instance_path"], ["<other>"]
        )
        stored = json.dumps(diagnostics)
        for sensitive in (
            private_name, "private-value", "private-response"
        ):
            self.assertNotIn(sensitive, stored)

    def test_diagnostics_are_bounded_and_deterministic(self):
        validator = Draft202012Validator({
            "allOf": [{"not": {"const": self.reference}} for _ in range(9)]
        })
        first = _request_schema_diagnostics(
            validator, self.reference, self.reference
        )
        second = _request_schema_diagnostics(
            validator, self.reference, self.reference
        )
        self.assertEqual(first, second)
        self.assertEqual(len(first["errors"]), 5)
        self.assertTrue(first["truncated"])
        json.dumps(first, allow_nan=False)

    def test_success_has_no_rejection_diagnostics(self):
        provider = Mock()
        provider.last_response_metadata = None
        response = json.dumps(self.reference)
        provider.generate.return_value = response
        client = GridBoundedBenchmarkClient(provider, self.reference)
        self.assertEqual(
            client.generate("Propose", schema=self.schema), response
        )
        self.assertNotIn(
            "request_schema_diagnostics", client.calls[0]
        )

    def test_provider_failure_has_no_schema_details_or_raw_message(self):
        provider = Mock()
        provider.last_response_metadata = None
        provider.generate.side_effect = TimeoutError("private-provider-error")
        client = GridBoundedBenchmarkClient(provider, self.reference)
        with self.assertRaises(TimeoutError):
            client.generate("Propose", schema=self.schema)
        record = client.calls[0]
        self.assertEqual(record["rejection_reason"], "provider_error")
        self.assertNotIn("request_schema_diagnostics", record)
        self.assertNotIn("private-provider-error", json.dumps(record))


if __name__ == "__main__":
    unittest.main()
