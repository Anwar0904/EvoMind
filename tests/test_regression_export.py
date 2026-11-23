from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile, ZIP_STORED

import numpy as np

from backend.data.regression_csv import _prepare_regression_frame
from backend.evaluation.regression_final import evaluate_regression_final
from backend.evolution.regression_search import run_csv_regression_search
from backend.ml.regression import build_regression_pipeline
from backend.models.regression import (
    export_regression, inspect_regression, predict_regression_csv, read_prediction_csv,
)


class RegressionExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.csv = cls.root / "source.csv"
        cls.csv.write_text("x,category,y\n" + "".join(
            f"{i},g{i%4},{2*i+np.sin(i)}\n" for i in range(60)))
        cls.report = run_csv_regression_search(
            cls.csv, target_column="y", numeric_columns=["x"], max_evaluations=1)
        cls.receipt, cls.receipt_path = evaluate_regression_final(
            cls.csv, cls.report, output_dir=cls.root / "final")
        cls.model = cls.root / "model.zip"
        cls.metadata = export_regression(
            cls.csv, cls.report, cls.receipt, output_path=cls.model)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_roundtrip_predictions_match_development_only_model(self):
        X, y, cats, p = _prepare_regression_frame(
            self.csv, target_column="y", numeric_columns=["x"])
        dev = p["partition"]["train_indices"] + p["partition"]["validation_indices"]
        pipeline = build_regression_pipeline(self.report["result"]["best_pipeline"], ["x"], cats)
        pipeline.fit(X.iloc[dev], y.iloc[dev])
        new = self.root / "new.csv"
        new.write_text("category,x\nunseen,100\ng1,\n,101\n")
        rows, _ = read_prediction_csv(new, self.metadata)
        expected = pipeline.predict(rows)
        output = predict_regression_csv(self.model, new, trusted=True)
        np.testing.assert_allclose(output["predictions"], expected, rtol=0, atol=1e-10)
        self.assertEqual(output["row_count"], 3)
        self.assertEqual(self.metadata["training_rows"], len(dev))
        self.assertFalse(self.metadata["test_rescored"])
        self.assertIsNone(self.metadata["refit_model_test_metrics"])
        self.assertEqual(json.loads(self.receipt_path.read_text()), self.receipt)

    def test_bad_link_changed_csv_and_existing_output_start_no_fit(self):
        with patch("backend.models.regression._run") as worker:
            for field, value in (("status", "failed"), ("source_search_sha256", "0"*64),
                                 ("holdout_id", "0"*64), ("test_used_for_selection", True)):
                receipt = deepcopy(self.receipt)
                receipt[field] = value
                with self.assertRaises(ValueError):
                    export_regression(self.csv, self.report, receipt, output_path=self.root / "bad.zip")
            receipt = deepcopy(self.receipt)
            receipt["environment"]["python"] = "0"
            with self.assertRaises(ValueError):
                export_regression(self.csv, self.report, receipt, output_path=self.root / "bad.zip")
            changed = self.root / "changed.csv"
            changed.write_text(self.csv.read_text().replace("0,g0,0.0", "0,g0,0.25"))
            with self.assertRaises(ValueError):
                export_regression(changed, self.report, self.receipt, output_path=self.root / "bad.zip")
            with self.assertRaises(FileExistsError):
                export_regression(self.csv, self.report, self.receipt, output_path=self.model)
            worker.assert_not_called()

    def test_only_development_rows_sent_to_fit_worker(self):
        def observe(target, args, timeout):
            X, y = args[1:3]
            p = self.report["data_provenance"]["partition"]
            self.assertEqual(set(X.index), set(p["train_indices"] + p["validation_indices"]))
            self.assertTrue(set(X.index).isdisjoint(p["reserved_test_indices"]))
            self.assertEqual(list(X.index), list(y.index))
            raise RuntimeError("Stop after input inspection")
        path = self.root / "inspection.zip"
        with patch("backend.models.regression._run", side_effect=observe):
            with self.assertRaises(RuntimeError):
                export_regression(self.csv, self.report, self.receipt, output_path=path)
        self.assertFalse(path.exists())

    def test_prediction_schema_rejects_bad_inputs_before_deserialization(self):
        invalid = ["x,y\n1,2\n", "x,category,y\n1,g,2\n",
                   "x,x\n1,2\n", "x,category\noops,g\n",
                   "x,category\ninf,g\n", "x,category\n1\n", "x,category\n"]
        with patch("backend.models.regression._run") as worker:
            for index, text in enumerate(invalid):
                path = self.root / f"invalid{index}.csv"
                path.write_text(text)
                with self.assertRaises(ValueError):
                    predict_regression_csv(self.model, path, trusted=True)
            worker.assert_not_called()

    def test_untrusted_bundle_and_corruption_rejected_before_load(self):
        with self.assertRaises(ValueError):
            predict_regression_csv(self.model, self.csv)
        with ZipFile(self.model) as z:
            metadata, model = json.loads(z.read("metadata.json")), z.read("model.zip")
        for index, change in enumerate(("payload", "runtime", "schema")):
            m = deepcopy(metadata)
            blob = model
            if change == "payload":
                blob += b"tampered"
            elif change == "runtime":
                m["environment"]["python"] = "0"
            else:
                m["feature_columns"] = ["x", "x"]
            path = self.root / f"tamper{index}.zip"
            with ZipFile(path, "w", ZIP_STORED) as z:
                z.writestr("metadata.json", json.dumps(m))
                z.writestr("model.zip", blob)
            with patch("joblib.load") as loader:
                with self.assertRaises(ValueError):
                    inspect_regression(path)
                loader.assert_not_called()

    def test_export_timeout_publishes_no_model(self):
        path = self.root / "timeout.zip"
        with self.assertRaises(TimeoutError):
            export_regression(self.csv, self.report, self.receipt,
                              output_path=path, timeout_seconds=0.000001)
        self.assertFalse(path.exists())
        self.assertEqual(list(self.root.glob(".regression-export-*")), [])

    def test_prediction_timeout_and_invalid_timeouts(self):
        path = self.root / "timeout-input.csv"
        path.write_text("x,category\n1,g1\n")
        with self.assertRaises(TimeoutError):
            predict_regression_csv(self.model, path, trusted=True, timeout_seconds=0.000001)
        for value in (True, 0, -1, float("nan")):
            with self.assertRaises(ValueError):
                predict_regression_csv(self.model, path, trusted=True, timeout_seconds=value)


if __name__ == "__main__":
    unittest.main()
