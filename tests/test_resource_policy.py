import json
import unittest
from pathlib import Path

from backend.core.policy import (
    ResourcePolicy,
    validate_experiment_submission,
)


EXAMPLE_PATH = (
    Path(__file__).resolve().parents[1]
    / "contracts"
    / "examples"
    / "experiment-request.v1.json"
)


class ResourcePolicyTests(unittest.TestCase):
    def setUp(self):
        self.payload = json.loads(EXAMPLE_PATH.read_text(encoding="utf-8"))
        self.policy = ResourcePolicy()

    def test_example_is_accepted(self):
        self.assertEqual(
            validate_experiment_submission(self.payload, self.policy),
            [],
        )

    def test_exact_ceilings_are_accepted(self):
        self.payload["resource_limits"] = {
            "timeout_seconds": 300,
            "memory_limit_mb": 1024,
            "cpu_threads": 2,
        }
        self.assertEqual(
            validate_experiment_submission(self.payload, self.policy),
            [],
        )

    def test_each_exceeded_ceiling_is_rejected(self):
        for field, value in (
            ("timeout_seconds", 301),
            ("memory_limit_mb", 1025),
            ("cpu_threads", 3),
        ):
            with self.subTest(field=field):
                payload = {
                    **self.payload,
                    "resource_limits": {
                        **self.payload["resource_limits"],
                        field: value,
                    },
                }
                errors = validate_experiment_submission(payload, self.policy)
                self.assertTrue(any(
                    e["rule"] == "resource_ceiling"
                    and e["path"] == f"$.resource_limits.{field}"
                    for e in errors
                ))

    def test_custom_policy_is_applied(self):
        policy = ResourcePolicy(max_cpu_threads=1)
        self.payload["resource_limits"]["cpu_threads"] = 2
        errors = validate_experiment_submission(self.payload, policy)
        self.assertTrue(any(
            e["rule"] == "resource_ceiling"
            and e["path"] == "$.resource_limits.cpu_threads"
            for e in errors
        ))

    def test_invalid_policy_values_are_rejected(self):
        for field in (
            "max_timeout_seconds",
            "max_memory_limit_mb",
            "max_cpu_threads",
        ):
            for value in (0, -1, True, "2", 1.5):
                with self.subTest(field=field, value=value):
                    with self.assertRaises(ValueError):
                        ResourcePolicy(**{field: value})

    def test_malformed_requests_return_schema_errors(self):
        for payload in (None, [], {}, {"resource_limits": None}):
            with self.subTest(payload=payload):
                errors = validate_experiment_submission(payload, self.policy)
                self.assertTrue(errors)
                self.assertFalse(any(
                    e["rule"] == "resource_ceiling" for e in errors
                ))


if __name__ == "__main__":
    unittest.main()