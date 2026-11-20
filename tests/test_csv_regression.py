import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from backend.data.regression_csv import prepare_regression_csv
from backend.evolution.regression_search import run_csv_regression_search, _evaluate
from backend.ml.regression import GRIDS, candidates, build_regression_pipeline, validate_regression_pipeline


class RegressionCSVTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "regression.csv"
        self.path.write_text("x,category,value\n" + "".join(
            f"{i-40},g{i%9},{2.3*i + np.sin(i)}\n" for i in range(90)))

    def run_search(self, **overrides):
        return run_csv_regression_search(
            self.path, target_column="value", numeric_columns=["x"], **overrides)

    def test_both_strategies_score_seven_families_and_evolution_mutates(self):
        before = self.path.read_bytes()
        for strategy in ("random", "mutation_only"):
            r = self.run_search(strategy=strategy, max_evaluations=9)
            self.assertEqual(r["actual_fit_evaluations"], 9)
            self.assertEqual(r["actual_model_calls"], 0)
            self.assertEqual({a["pipeline"]["model"]["name"] for a in r["result"]["ranked"]}, set(GRIDS))
            self.assertEqual(len({json.dumps(a["pipeline"], sort_keys=True)
                                  for a in r["result"]["attempts"]}), 9)
            ranked = r["result"]["ranked"]
            self.assertEqual(ranked[0]["metrics"]["rmse"], min(a["metrics"]["rmse"] for a in ranked))
            self.assertEqual(r["result"]["best_pipeline"], ranked[0]["pipeline"])
            self.assertEqual(r["reserved_test_evaluation"], "not_performed")
            if strategy == "mutation_only":
                self.assertIn("mutation", [h["operator"] for h in r["result"]["history"]])
            json.dumps(r, allow_nan=False)
        self.assertEqual(before, self.path.read_bytes())

    def test_partitions_and_preprocessing_use_training_only(self):
        X, y, Xv, yv, cats, prov = prepare_regression_csv(
            self.path, target_column="value", numeric_columns=["x"])
        parts = prov["partition"]
        self.assertTrue(set(parts["train_indices"]).isdisjoint(parts["validation_indices"]))
        self.assertTrue(set(parts["reserved_test_indices"]).isdisjoint(X.index.union(Xv.index)))
        self.assertEqual(set(X.index) | set(Xv.index) | set(parts["reserved_test_indices"]), set(range(90)))
        model = build_regression_pipeline(candidates()[0], ["x"], cats)
        model.fit(X, y)
        scaler = model.named_steps["preprocessor"].named_transformers_["numeric"].named_steps["scaler"]
        self.assertAlmostEqual(scaler.mean_[0], X["x"].mean())
        unknown = Xv.copy()
        unknown["category"] = "unseen"
        self.assertTrue(np.isfinite(model.predict(unknown)).all())

    def test_invalid_data_and_controls_start_no_fits(self):
        original = self.path.read_text()
        invalid = [original.replace("0.0", "", 1), original.replace("0.0", "inf", 1),
                   original.replace("0.0", "oops", 1), original.replace("x,category,value", "x,x,value")]
        with patch("backend.evolution.regression_search._evaluate") as worker:
            for text in invalid:
                self.path.write_text(text)
                with self.assertRaises(ValueError):
                    self.run_search()
            self.path.write_text(original)
            for kwargs in ({"max_evaluations": True}, {"strategy": "llm_guided"},
                           {"timeout_seconds": float("nan")}, {"test_seed": -1},
                           {"validation_fraction": 0.99}):
                with self.assertRaises(ValueError):
                    self.run_search(**kwargs)
            worker.assert_not_called()

    def test_failures_count_and_no_winner_is_reported(self):
        with patch("backend.evolution.regression_search._evaluate",
                   return_value={"status": "failed", "error_type": "TimeoutError"}):
            r = self.run_search(max_evaluations=3)
        self.assertEqual(r["actual_fit_evaluations"], 3)
        self.assertEqual(r["status"], "failed")
        self.assertIsNone(r["result"]["best_pipeline"])
        self.assertEqual(r["result"]["ranked"], [])

    def test_worker_timeout_is_bounded_and_grid_is_strict(self):
        prepared = prepare_regression_csv(self.path, target_column="value", numeric_columns=["x"])
        r = _evaluate(candidates()[0], prepared[:5], ["x"], 0.000001)
        self.assertEqual(r["error_type"], "TimeoutError")
        for spec in candidates():
            self.assertTrue(validate_regression_pipeline(spec))
        spec = candidates()[0]
        spec["model"]["hyperparameters"]["alpha"] = True
        self.assertFalse(validate_regression_pipeline(spec))
        spec["task_type"] = "classification"
        self.assertFalse(validate_regression_pipeline(spec))

    def test_regression_dispatch_and_classification_default(self):
        from scripts.demo_csv_search import main
        with patch("scripts.demo_csv_regression.main", return_value={"task_type": "regression"}) as reg:
            self.assertEqual(main(["--task", "regression", "--csv", "a.csv", "--target", "y"]),
                             {"task_type": "regression"})
            reg.assert_called_once_with(["--csv", "a.csv", "--target", "y"])
        # Existing parser still rejects invalid classification choices before starting fits.
        with self.assertRaises(SystemExit):
            main(["--csv", "a.csv", "--target", "y", "--strategy", "invalid"])
