import unittest
from copy import deepcopy
from uuid import uuid4

from backend.experiments.validation import validate_experiment_result


class ExperimentResultTests(unittest.TestCase):
    def setUp(self):
        # Synthetic test fixture, not a measured experiment.
        self.result = {
            "schema_version": "1.0",
            "experiment_id": str(uuid4()),
            "project_id": str(uuid4()),
            "run_id": str(uuid4()),
            "status": "completed",
            "finished_at": "2026-09-27T12:00:00Z",
            "duration_seconds": 1.0,
            "validation_metrics": {
                "accuracy": 0.75,
                "f1_macro": 0.70,
            },
            "error": None,
        }

    def test_completed_result_is_accepted(self):
        self.assertEqual(validate_experiment_result(self.result), [])

    def test_failed_and_rejected_results_are_accepted(self):
        for status in ("failed", "rejected"):
            with self.subTest(status=status):
                result = deepcopy(self.result)
                result["status"] = status
                result["validation_metrics"] = None
                result["error"] = {
                    "code": "TEST_ERROR",
                    "message": "Synthetic test error.",
                }
                self.assertEqual(validate_experiment_result(result), [])

    def test_cancelled_result_without_metrics_is_accepted(self):
        self.result["status"] = "cancelled"
        self.result["validation_metrics"] = None
        self.assertEqual(validate_experiment_result(self.result), [])

    def test_completed_result_requires_metrics(self):
        self.result["validation_metrics"] = None
        self.assertTrue(validate_experiment_result(self.result))

    def test_completed_result_cannot_have_error(self):
        self.result["error"] = {
            "code": "TEST_ERROR",
            "message": "Synthetic test error.",
        }
        self.assertTrue(validate_experiment_result(self.result))

    def test_unsuccessful_results_cannot_have_metrics(self):
        for status in ("failed", "rejected", "cancelled"):
            with self.subTest(status=status):
                result = deepcopy(self.result)
                result["status"] = status
                result["error"] = {
                    "code": "TEST_ERROR",
                    "message": "Synthetic test error.",
                }
                self.assertTrue(validate_experiment_result(result))

    def test_failed_and_rejected_results_require_error(self):
        for status in ("failed", "rejected"):
            with self.subTest(status=status):
                result = deepcopy(self.result)
                result["status"] = status
                result["validation_metrics"] = None
                self.assertTrue(validate_experiment_result(result))

    def test_metric_bounds(self):
        for field in ("accuracy", "f1_macro"):
            for value in (-0.1, 1.1):
                with self.subTest(field=field, value=value):
                    result = deepcopy(self.result)
                    result["validation_metrics"][field] = value
                    self.assertTrue(validate_experiment_result(result))

    def test_nonfinite_numbers_are_rejected(self):
        for field in ("duration_seconds", "accuracy", "f1_macro"):
            for value in (float("nan"), float("inf"), float("-inf")):
                with self.subTest(field=field, value=value):
                    result = deepcopy(self.result)
                    if field == "duration_seconds":
                        result[field] = value
                    else:
                        result["validation_metrics"][field] = value

                    errors = validate_experiment_result(result)
                    self.assertTrue(any(
                        error["rule"] == "finite_number"
                        for error in errors
                    ))

    def test_invalid_timestamps_are_rejected(self):
        for timestamp in (
            "not-a-date",
            "2026-02-30T12:00:00Z",
            "2026-09-27T12:00:00",
            "2026-09-27T17:00:00+05:00",
        ):
            with self.subTest(timestamp=timestamp):
                result = deepcopy(self.result)
                result["finished_at"] = timestamp
                self.assertTrue(validate_experiment_result(result))

    def test_fractional_seconds_are_accepted(self):
        self.result["finished_at"] = "2026-09-27T12:00:00.123456Z"
        self.assertEqual(validate_experiment_result(self.result), [])

    def test_invalid_uuid_is_rejected(self):
        self.result["experiment_id"] = "invalid"
        errors = validate_experiment_result(self.result)
        self.assertTrue(any(
            error["path"] == "$.experiment_id"
            and error["rule"] == "format"
            for error in errors
        ))

    def test_negative_duration_is_rejected(self):
        self.result["duration_seconds"] = -1
        self.assertTrue(validate_experiment_result(self.result))

    def test_nonterminal_status_is_rejected(self):
        self.result["status"] = "running"
        self.assertTrue(validate_experiment_result(self.result))


if __name__ == "__main__":
    unittest.main()