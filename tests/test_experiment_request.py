import unittest
from uuid import uuid4

from backend.core.validation import validate_experiment_request


class ExperimentRequestTests(unittest.TestCase):
    def setUp(self):
        # Synthetic IDs for validation tests; no database records are created.
        self.payload = {
            "schema_version": "1.0",
            "experiment_id": str(uuid4()),
            "project_id": str(uuid4()),
            "run_id": str(uuid4()),
            "dataset_version_id": str(uuid4()),
            "pipeline_version_id": str(uuid4()),
            "evaluation_protocol_id": str(uuid4()),
            "random_seed": 42,
            "resource_limits": {
                "timeout_seconds": 60,
                "memory_limit_mb": 512,
                "cpu_threads": 1,
            },
            "parent_experiment_ids": [],
            "generation": 0,
            "retry_of_experiment_id": None,
        }

    def test_valid_request(self):
        self.assertEqual(validate_experiment_request(self.payload), [])

    def test_missing_required_field(self):
        del self.payload["dataset_version_id"]
        errors = validate_experiment_request(self.payload)
        self.assertTrue(any(e["rule"] == "required" for e in errors))

    def test_invalid_uuid(self):
        self.payload["experiment_id"] = "not-a-uuid"
        errors = validate_experiment_request(self.payload)
        self.assertTrue(any(
            e["path"] == "$.experiment_id" and e["rule"] == "format"
            for e in errors
        ))

    def test_invalid_cpu_limits(self):
        for value in (0, -1, "2", True):
            with self.subTest(value=value):
                self.payload["resource_limits"]["cpu_threads"] = value
                self.assertTrue(validate_experiment_request(self.payload))

    def test_unexpected_field(self):
        self.payload["python_code"] = "unrequested field"
        errors = validate_experiment_request(self.payload)
        self.assertTrue(any(
            e["rule"] == "additionalProperties" for e in errors
        ))

    def test_duplicate_parents(self):
        parent = str(uuid4())
        self.payload["parent_experiment_ids"] = [parent, parent]
        errors = validate_experiment_request(self.payload)
        self.assertTrue(any(e["rule"] == "uniqueItems" for e in errors))


if __name__ == "__main__":
    unittest.main()