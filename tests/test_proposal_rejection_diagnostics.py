from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import Mock

from backend.agents.comparison_execution import memory_record_hash
from backend.ai.benchmark_client import GridBoundedBenchmarkClient
from backend.evolution.search_space import classification_search_space


ROOT = Path(__file__).resolve().parents[1]


class ProposalRejectionDiagnosticsTests(unittest.TestCase):
    def setUp(self):
        self.reference = json.loads(
            (ROOT / "contracts/examples/pipeline.v1.json").read_text(
                encoding="utf-8"
            )
        )
        self.reference["model"]["hyperparameters"].update(
            C=1.0, max_iter=5000,
        )
        self.schema = json.loads(
            (ROOT / "contracts/pipeline.v1.schema.json").read_text(
                encoding="utf-8"
            )
        )
        self.space = classification_search_space(self.reference)
        self.provider = Mock()
        self.provider.last_response_metadata = None

    def client(self):
        return GridBoundedBenchmarkClient(
            self.provider, self.reference, search_space=self.space,
        )

    def rejected(self, response, reason, *, schema=None):
        self.provider.generate.return_value = response
        client = self.client()
        with self.assertRaises(ValueError):
            client.generate(
                "Propose a pipeline",
                schema=self.schema if schema is None else schema,
            )
        record = client.calls[0]
        self.assertEqual(client.model_calls, 1)
        self.assertEqual(record["status"], "failed_or_rejected")
        self.assertEqual(record["rejection_reason"], reason)
        self.assertEqual(
            record["submitted_prompt_sha256"],
            memory_record_hash(self.provider.generate.call_args.args[0]),
        )
        return record

    def test_nonstring_and_invalid_json_are_distinguished(self):
        record = self.rejected(None, "non_string_response")
        self.assertIsNone(record["response_sha256"])
        record = self.rejected("not JSON", "invalid_json")
        self.assertEqual(
            record["response_sha256"], memory_record_hash("not JSON")
        )

    def test_invalid_pipeline_is_distinguished_from_grid_mismatch(self):
        candidate = deepcopy(self.reference)
        del candidate["schema_version"]
        record = self.rejected(json.dumps(candidate), "invalid_pipeline")
        self.assertIsNone(record["equal_grid_candidate_different_hash"])

    def test_changed_grid_values_are_rejected(self):
        for field, value in (("C", 0.3), ("max_iter", 6000)):
            with self.subTest(field=field):
                candidate = deepcopy(self.reference)
                candidate["model"]["hyperparameters"][field] = value
                record = self.rejected(json.dumps(candidate), "outside_grid")
                self.assertIs(
                    record["equal_grid_candidate_different_hash"], False
                )

    def test_equal_numeric_value_is_normalized_to_declared_grid_member(self):
        candidate = deepcopy(self.reference)
        candidate["model"]["hyperparameters"]["C"] = 1
        self.assertEqual(candidate, self.reference)
        self.assertNotEqual(
            memory_record_hash(candidate), memory_record_hash(self.reference)
        )
        original_response = json.dumps(candidate)
        self.provider.generate.return_value = original_response
        client = self.client()
        returned = client.generate("Propose", schema=self.schema)
        canonical = json.loads(returned)
        self.assertIs(type(canonical["model"]["hyperparameters"]["C"]), float)
        self.assertEqual(
            memory_record_hash(canonical), memory_record_hash(self.reference)
        )
        record = client.calls[0]
        self.assertEqual(record["status"], "valid_grid_proposal")
        self.assertIs(record["response_normalized"], True)
        self.assertEqual(
            record["response_sha256"], memory_record_hash(original_response)
        )
        self.assertEqual(
            record["returned_response_sha256"], memory_record_hash(returned)
        )
        self.assertEqual(
            record["accepted_pipeline_sha256"], memory_record_hash(canonical)
        )

    def test_excluded_grid_member_is_a_request_schema_violation(self):
        schema = deepcopy(self.schema)
        schema.setdefault("allOf", []).append({
            "not": {"enum": [deepcopy(self.reference)]}
        })
        original = deepcopy(schema)
        record = self.rejected(
            json.dumps(self.reference), "request_schema_violation",
            schema=schema,
        )
        self.assertIsNone(record["equal_grid_candidate_different_hash"])
        self.assertEqual(schema, original)

    def test_provider_error_does_not_store_exception_message(self):
        sensitive = "private-provider-message-do-not-record"
        self.provider.generate.side_effect = TimeoutError(sensitive)
        client = self.client()
        with self.assertRaises(TimeoutError):
            client.generate("Propose", schema=self.schema)
        record = client.calls[0]
        self.assertEqual(record["rejection_reason"], "provider_error")
        self.assertEqual(record["error_type"], "TimeoutError")
        self.assertIsNone(record["response_sha256"])
        self.assertNotIn(sensitive, json.dumps(record))

    def test_invalid_response_content_is_not_stored(self):
        sensitive = "private-response-content-do-not-record"
        record = self.rejected(sensitive, "invalid_json")
        self.assertNotIn(sensitive, json.dumps(record))

    def test_success_hashes_the_actual_submitted_prompt(self):
        response = json.dumps(self.reference)
        self.provider.generate.return_value = response
        client = self.client()
        original_schema = deepcopy(self.schema)
        self.assertEqual(
            client.generate("Propose", schema=self.schema), response
        )
        record = client.calls[0]
        submitted = self.provider.generate.call_args.args[0]
        self.assertEqual(record["status"], "valid_grid_proposal")
        self.assertEqual(
            record["submitted_prompt_sha256"], memory_record_hash(submitted)
        )
        self.assertEqual(record["prompt_sha256"], memory_record_hash("Propose"))
        self.assertNotEqual(
            record["submitted_prompt_sha256"], record["prompt_sha256"]
        )
        self.assertNotIn("rejection_reason", record)
        self.assertEqual(self.schema, original_schema)


    def test_mixed_proposal_prompt_allows_forest_without_logistic_only_rule(self):
        from backend.ai.proposals import propose_pipeline

        forest = deepcopy(self.space["reference_pipelines"][1])
        self.provider.generate.return_value = json.dumps(forest)
        candidate = propose_pipeline(
            self.client(), self.reference, "Improve validation macro F1"
        )
        self.assertEqual(candidate, forest)
        submitted = self.provider.generate.call_args.args[0]
        self.assertIn(
            "choose logistic_regression or random_forest", submitted
        )
        self.assertNotIn("and model logistic_regression", submitted)
        self.assertIn(chr(10) + "Benchmark controls:", submitted)
        self.assertNotIn(chr(92) + "nBenchmark controls:", submitted)

    def test_logistic_benchmark_still_instructs_and_enforces_logistic_family(self):
        from backend.ai.proposals import propose_pipeline

        self.provider.generate.return_value = json.dumps(self.reference)
        client = GridBoundedBenchmarkClient(self.provider, self.reference)
        candidate = propose_pipeline(
            client, self.reference, "Improve validation macro F1"
        )
        self.assertEqual(candidate, self.reference)
        submitted = self.provider.generate.call_args.args[0]
        self.assertIn("keep logistic regression", submitted)
        self.provider.generate.return_value = json.dumps(
            self.space["reference_pipelines"][1]
        )
        with self.assertRaisesRegex(ValueError, "outside"):
            propose_pipeline(
                client, self.reference, "Improve validation macro F1"
            )



if __name__ == "__main__":
    unittest.main()
