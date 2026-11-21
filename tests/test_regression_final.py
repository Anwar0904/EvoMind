from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from backend.data.regression_csv import _prepare_regression_frame
from backend.evolution.regression_search import run_csv_regression_search
from backend.evaluation.regression_final import evaluate_regression_final
from backend.ml.regression import build_regression_pipeline


class RegressionFinalTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.csv = Path(self.tmp.name) / "data.csv"
        self.csv.write_text("x,category,y\n" + "".join(
            f"{i},g{i%5},{3*i + np.sin(i)}\n" for i in range(70)))
        self.output = Path(self.tmp.name) / "final"
        # Selection fixture only; final scoring uses an actual spawned worker.
        with patch("backend.evolution.regression_search._evaluate", return_value={
                "status": "completed", "metrics": {"rmse": 4., "mae": 3., "r2": .9},
                "warning_categories": []}):
            self.report = run_csv_regression_search(
                self.csv, target_column="y", numeric_columns=["x"], max_evaluations=2)

    def final(self, report=None, **kwargs):
        return evaluate_regression_final(
            self.csv, self.report if report is None else report,
            output_dir=self.output, **kwargs)

    def test_real_refit_matches_independent_development_only_score(self):
        before = deepcopy(self.report)
        receipt, path = self.final()
        self.assertEqual(receipt["status"], "completed")
        X, y, cats, prov = _prepare_regression_frame(
            self.csv, target_column="y", numeric_columns=["x"])
        parts = prov["partition"]
        dev = parts["train_indices"] + parts["validation_indices"]
        test = parts["reserved_test_indices"]
        model = build_regression_pipeline(self.report["result"]["best_pipeline"], ["x"], cats)
        model.fit(X.iloc[dev], y.iloc[dev])
        pred = model.predict(X.iloc[test])
        expected = {"rmse": np.sqrt(mean_squared_error(y.iloc[test], pred)),
                    "mae": mean_absolute_error(y.iloc[test], pred),
                    "r2": r2_score(y.iloc[test], pred)}
        for name, value in expected.items():
            self.assertAlmostEqual(receipt["test_metrics"][name], value)
        self.assertEqual(self.report, before)
        self.assertEqual(json.loads(path.read_text()), receipt)
        self.assertFalse(receipt["test_used_for_selection"])
        self.assertEqual(receipt["development_rows"], len(dev))
        with patch("backend.evaluation.regression_final._evaluate") as worker:
            other = deepcopy(self.report)
            other["strategy"] = "random"
            with self.assertRaisesRegex(ValueError, "already"):
                self.final(other)
            worker.assert_not_called()

    def test_bad_reports_and_changed_source_start_no_worker(self):
        variants = []
        for key, value in [("mode", "bounded_csv_classification_search"), ("status", "failed"),
                           ("actual_fit_evaluations", True), ("reserved_test_evaluation", "completed")]:
            r = deepcopy(self.report)
            r[key] = value
            variants.append(r)
        r = deepcopy(self.report)
        r["result"]["best_pipeline"] = r["result"]["attempts"][1]["pipeline"]
        variants.append(r)
        r = deepcopy(self.report)
        r["result"]["ranked"].reverse()
        variants.append(r)
        r = deepcopy(self.report)
        r["data_provenance"]["partition"]["reserved_test_indices"][0] = 999
        variants.append(r)
        r = deepcopy(self.report)
        r["controls"]["test_seed"] = 1
        variants.append(r)
        r = deepcopy(self.report)
        r["result"]["attempts"][0]["metrics"]["rmse"] = float("nan")
        variants.append(r)
        with patch("backend.evaluation.regression_final._evaluate") as worker:
            for report in variants:
                with self.subTest(report=report):
                    with self.assertRaises(ValueError):
                        self.final(report)
            self.csv.write_text(self.csv.read_text().replace("0,g0,0.0", "0,g0,0.5"))
            with self.assertRaises(ValueError):
                self.final()
            worker.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_timeout_failure_consumes_receipt(self):
        receipt, path = self.final(timeout_seconds=0.000001)
        self.assertEqual(receipt["status"], "failed")
        self.assertNotIn("test_metrics", receipt)
        self.assertEqual(receipt["error_type"], "TimeoutError")
        with self.assertRaises(ValueError):
            self.final()
        self.assertEqual(json.loads(path.read_text()), receipt)

    def test_malformed_worker_and_startup_failure_preserve_failed_receipts(self):
        for outcome in ({"status": "completed", "metrics": {"rmse": True}},
                        {"status": "failed", "error_type": "WorkerExited"}):
            with tempfile.TemporaryDirectory() as output:
                with patch("backend.evaluation.regression_final._evaluate", return_value=outcome):
                    receipt, _ = evaluate_regression_final(self.csv, self.report, output_dir=output)
                self.assertEqual(receipt["status"], "failed")
                with self.assertRaises(ValueError):
                    evaluate_regression_final(self.csv, self.report, output_dir=output)
        with patch("backend.evaluation.regression_final._evaluate", side_effect=OSError("private text")):
            receipt, _ = self.final()
        self.assertEqual(receipt["error_type"], "OSError")
        self.assertNotIn("private text", json.dumps(receipt))

    def test_claim_exists_before_worker_and_interruption_blocks_retry(self):
        def interrupted(*args):
            paths = list(self.output.glob("*.json"))
            self.assertEqual(len(paths), 1)
            self.assertEqual(json.loads(paths[0].read_text())["status"], "started")
            raise KeyboardInterrupt()
        with patch("backend.evaluation.regression_final._evaluate", side_effect=interrupted):
            with self.assertRaises(KeyboardInterrupt):
                self.final()
        with self.assertRaises(ValueError):
            self.final()

    def test_invalid_timeouts_start_no_worker(self):
        with patch("backend.evaluation.regression_final._evaluate") as worker:
            for timeout in (True, 0, -1, float("inf"), float("nan")):
                with self.assertRaises(ValueError):
                    self.final(timeout_seconds=timeout)
            worker.assert_not_called()


if __name__ == "__main__":
    unittest.main()
