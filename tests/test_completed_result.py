import json
import tempfile
import unittest
from pathlib import Path

from backend.experiments.results import (
    completed_classification_result,
    failed_classification_result,
    save_terminal_result,
)
from backend.experiments.storage import LocalExperimentStore
from backend.experiments.validation import validate_experiment_result


REQUEST_PATH = (
    Path(__file__).resolve().parents[1]
    / "contracts"
    / "examples"
    / "experiment-request.v1.json"
)


class CompletedResultTests(unittest.TestCase):
    def setUp(self):
        self.request = json.loads(REQUEST_PATH.read_text(encoding="utf-8"))
        self.metrics = {"accuracy": 0.9, "f1_macro": 0.8}

    def test_builds_valid_result_with_matching_ids(self):
        result = completed_classification_result(
            self.request, self.metrics, 1.25
        )
        self.assertEqual(validate_experiment_result(result), [])
        self.assertEqual(result["experiment_id"], self.request["experiment_id"])
        self.assertEqual(result["project_id"], self.request["project_id"])
        self.assertEqual(result["run_id"], self.request["run_id"])
        self.assertEqual(result["status"], "completed")
        self.assertTrue(result["finished_at"].endswith("Z"))

    def test_saved_result_reads_back_and_cannot_be_overwritten(self):
        result = completed_classification_result(
            self.request, self.metrics, 1.25
        )
        with tempfile.TemporaryDirectory() as directory:
            store = LocalExperimentStore(directory)
            path = save_terminal_result(result, store)

            self.assertTrue(path.is_file())
            self.assertEqual(store.load(result["experiment_id"]), result)
            with self.assertRaises(FileExistsError):
                save_terminal_result(result, store)

    def test_failed_result_has_error_and_no_metrics(self):
        result = failed_classification_result(
            self.request,
            code="EXECUTION_FAILED",
            message="Training failed.",
            duration_seconds=0.5,
        )
        self.assertEqual(validate_experiment_result(result), [])
        self.assertEqual(result["status"], "failed")
        self.assertIsNone(result["validation_metrics"])
        self.assertEqual(result["error"]["code"], "EXECUTION_FAILED")

    def test_invalid_request_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Invalid experiment request"):
            completed_classification_result({}, self.metrics, 1.25)

    def test_invalid_metrics_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Invalid experiment result"):
            completed_classification_result(
                self.request,
                {"accuracy": 1.5, "f1_macro": 0.8},
                1.25,
            )


if __name__ == "__main__":
    unittest.main()
