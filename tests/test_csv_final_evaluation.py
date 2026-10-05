from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import test_csv_final_inputs as fixtures
from backend.evaluation.csv_final import (
    prepare_csv_final_inputs,
    run_csv_final_evaluation,
)


class CSVFinalEvaluationTests(unittest.TestCase):
    setUp = fixtures.CSVFinalInputTests.setUp

    def frozen(self):
        return prepare_csv_final_inputs(self.path, self.report)

    def valid_worker_report(self):
        return {
            "test_metrics": {"accuracy": 0.75, "f1_macro": 0.73},
            "development_rows": 32,
            "test_rows": 8,
            "converged": True,
            "warnings": [],
        }

    def test_completed_receipt_matches_worker_and_freezes_inputs(self):
        original = deepcopy(self.report)
        frozen = self.frozen()
        directory = Path(self.directory.name) / "receipts"
        worker_report = self.valid_worker_report()
        with patch(
            "backend.evaluation.final_worker.evaluate_final_with_timeout",
            return_value=worker_report,
        ) as worker:
            result = run_csv_final_evaluation(
                self.path, self.report,
                receipt_directory=directory, timeout_seconds=12,
            )
        worker.assert_called_once()
        arguments = worker.call_args
        self.assertEqual(arguments.args[0], frozen.specification)
        self.assertEqual(
            arguments.kwargs["expected_fingerprints"],
            frozen.expected_fingerprints,
        )
        self.assertEqual(arguments.kwargs["timeout_seconds"], 12)
        self.assertEqual(
            arguments.args[1].X_development.index.tolist(),
            frozen.partition.X_development.index.tolist(),
        )
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["actual_final_fit_evaluations"], 1)
        self.assertEqual(result["actual_model_calls"], 0)
        self.assertFalse(result["promotion_allowed"])
        receipt = directory / (frozen.source_search_sha256 + ".json")
        self.assertEqual(json.loads(receipt.read_text()), result)
        worker_report["test_metrics"]["accuracy"] = 0
        self.assertEqual(result["report"]["test_metrics"]["accuracy"], 0.75)
        self.assertEqual(self.report, original)
        self.assertEqual(self.path.read_bytes(), self.original)

    def test_repeat_after_success_starts_no_second_worker(self):
        directory = Path(self.directory.name) / "receipts"
        with patch(
            "backend.evaluation.final_worker.evaluate_final_with_timeout",
            return_value=self.valid_worker_report(),
        ) as worker:
            first = run_csv_final_evaluation(
                self.path, self.report, receipt_directory=directory,
            )
            receipt = directory / (first["source_search_sha256"] + ".json")
            saved = receipt.read_bytes()
            with self.assertRaisesRegex(ValueError, "already reserved"):
                run_csv_final_evaluation(
                    self.path, self.report, receipt_directory=directory,
                )
        self.assertEqual(worker.call_count, 1)
        self.assertEqual(receipt.read_bytes(), saved)

    def test_timeout_records_failure_and_blocks_retry(self):
        directory = Path(self.directory.name) / "receipts"
        frozen = self.frozen()
        with patch(
            "backend.evaluation.final_worker.evaluate_final_with_timeout",
            side_effect=TimeoutError("private diagnostic detail"),
        ) as worker:
            with self.assertRaises(TimeoutError):
                run_csv_final_evaluation(
                    self.path, self.report, receipt_directory=directory,
                )
            with self.assertRaisesRegex(ValueError, "already reserved"):
                run_csv_final_evaluation(
                    self.path, self.report, receipt_directory=directory,
                )
        self.assertEqual(worker.call_count, 1)
        receipt = directory / (frozen.source_search_sha256 + ".json")
        saved = receipt.read_text()
        record = json.loads(saved)
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["error_type"], "TimeoutError")
        self.assertNotIn("private diagnostic detail", saved)
        self.assertNotIn("actual_final_fit_evaluations", record)

    def test_existing_started_receipt_blocks_worker(self):
        directory = Path(self.directory.name) / "receipts"
        directory.mkdir()
        frozen = self.frozen()
        receipt = directory / (frozen.source_search_sha256 + ".json")
        receipt.write_text('{"status": "started"}', encoding="utf-8")
        with patch(
            "backend.evaluation.final_worker.evaluate_final_with_timeout"
        ) as worker:
            with self.assertRaisesRegex(ValueError, "already reserved"):
                run_csv_final_evaluation(
                    self.path, self.report, receipt_directory=directory,
                )
        worker.assert_not_called()

    def test_invalid_controls_start_no_preparation(self):
        for timeout in (0, -1, True, "60", float("nan"), float("inf")):
            with self.subTest(timeout=timeout):
                with patch(
                    "backend.evaluation.csv_final.prepare_csv_final_inputs"
                ) as preparation:
                    with self.assertRaises(ValueError):
                        run_csv_final_evaluation(
                            self.path, self.report,
                            receipt_directory=Path(self.directory.name),
                            timeout_seconds=timeout,
                        )
                preparation.assert_not_called()
        for directory in (None, "", "   ", 123):
            with self.subTest(directory=directory):
                with patch(
                    "backend.evaluation.csv_final.prepare_csv_final_inputs"
                ) as preparation:
                    with self.assertRaises(ValueError):
                        run_csv_final_evaluation(
                            self.path, self.report, receipt_directory=directory,
                        )
                preparation.assert_not_called()

    def test_changed_source_starts_no_worker_and_creates_no_receipt(self):
        directory = Path(self.directory.name) / "receipts"
        self.path.write_bytes(self.original + b"40,region_0,class_0\n")
        with patch(
            "backend.evaluation.final_worker.evaluate_final_with_timeout"
        ) as worker:
            with self.assertRaises(ValueError):
                run_csv_final_evaluation(
                    self.path, self.report, receipt_directory=directory,
                )
        worker.assert_not_called()
        self.assertFalse(directory.exists())

    def test_invalid_worker_reports_leave_failed_receipts(self):
        invalid = []
        for name, value in (
            ("development_rows", 31),
            ("test_rows", 9),
            ("converged", "yes"),
            ("warnings", None),
        ):
            report = self.valid_worker_report()
            report[name] = value
            invalid.append(report)
        for value in (True, -0.1, 1.1, float("nan")):
            report = self.valid_worker_report()
            report["test_metrics"]["accuracy"] = value
            invalid.append(report)
        for index, report in enumerate(invalid):
            directory = Path(self.directory.name) / f"receipt-{index}"
            with patch(
                "backend.evaluation.final_worker.evaluate_final_with_timeout",
                return_value=report,
            ):
                with self.assertRaises(ValueError):
                    run_csv_final_evaluation(
                        self.path, self.report, receipt_directory=directory,
                    )
            records = list(directory.glob("*.json"))
            self.assertEqual(len(records), 1)
            self.assertEqual(json.loads(records[0].read_text())["status"], "failed")

    def test_concurrent_attempts_start_only_one_worker(self):
        frozen = self.frozen()
        directory = Path(self.directory.name) / "receipts"

        def attempt():
            try:
                return run_csv_final_evaluation(
                    self.path, self.report, receipt_directory=directory,
                )["status"]
            except ValueError as exc:
                if "already reserved" not in str(exc):
                    raise
                return "blocked"

        with patch(
            "backend.evaluation.csv_final.prepare_csv_final_inputs",
            return_value=frozen,
        ):
            with patch(
                "backend.evaluation.final_worker.evaluate_final_with_timeout",
                return_value=self.valid_worker_report(),
            ) as worker:
                with ThreadPoolExecutor(max_workers=2) as executor:
                    outcomes = list(executor.map(lambda _: attempt(), range(2)))
        self.assertEqual(sorted(outcomes), ["blocked", "completed"])
        self.assertEqual(worker.call_count, 1)

    def test_real_spawned_final_fit_saves_finite_metrics(self):
        directory = Path(self.directory.name) / "receipts"
        result = run_csv_final_evaluation(
            self.path, self.report,
            receipt_directory=directory, timeout_seconds=30,
        )
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["report"]["development_rows"], 32)
        self.assertEqual(result["report"]["test_rows"], 8)
        self.assertEqual(result["actual_final_fit_evaluations"], 1)
        json.dumps(result, allow_nan=False)
        self.assertEqual(self.path.read_bytes(), self.original)


if __name__ == "__main__":
    unittest.main()
