import json
import multiprocessing as mp
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd

from backend.evaluation import final as final_module
from backend.evaluation import final_worker
from backend.evaluation.provenance import fingerprint_partitions
from backend.evaluation.test_partition import (
    DevelopmentTestSplit,
    reserve_classification_test_set,
)


ROOT = Path(__file__).resolve().parents[1]


class FinalWorkerTests(unittest.TestCase):
    def setUp(self):
        X = pd.DataFrame({"value": [float(i) for i in range(20)]})
        y = pd.Series([i % 2 for i in range(20)], name="outcome")
        self.partition = reserve_classification_test_set(X, y)
        self.expected = fingerprint_partitions(self.partition)
        self.specification = json.loads(
            (ROOT / "contracts/examples/pipeline.v1.json").read_text(
                encoding="utf-8"
            )
        )
        self.specification["model"]["hyperparameters"]["max_iter"] = 5000

    def evaluate(self, **options):
        settings = {
            "numeric_columns": ["value"],
            "categorical_columns": [],
            "expected_fingerprints": self.expected,
            "timeout_seconds": 30,
        }
        settings.update(options)
        return final_worker.evaluate_final_with_timeout(
            self.specification, self.partition, **settings
        )

    def test_spawned_worker_returns_finite_test_metrics_without_mutating_inputs(self):
        original = deepcopy(self.partition)
        specification = deepcopy(self.specification)
        report = self.evaluate()
        self.assertEqual(report["development_rows"], 16)
        self.assertEqual(report["test_rows"], 4)
        for score in report["test_metrics"].values():
            self.assertGreaterEqual(score, 0)
            self.assertLessEqual(score, 1)
        self.assertIsInstance(report["converged"], bool)
        json.dumps(report, allow_nan=False)
        self.assertEqual(self.specification, specification)
        for name in ("X_development", "X_test"):
            pd.testing.assert_frame_equal(
                getattr(self.partition, name), getattr(original, name)
            )
        for name in ("y_development", "y_test"):
            pd.testing.assert_series_equal(
                getattr(self.partition, name), getattr(original, name)
            )

    def test_reused_evaluator_trains_only_on_development_rows(self):
        original_train = final_module.train_classification_pipeline
        with patch.object(
            final_module, "train_classification_pipeline",
            wraps=original_train,
        ) as train:
            final_module.evaluate_final_classification(
                self.specification, self.partition,
                numeric_columns=["value"], categorical_columns=[],
            )
        X, y = train.call_args.args[1:3]
        pd.testing.assert_frame_equal(X, self.partition.X_development)
        pd.testing.assert_series_equal(y, self.partition.y_development)
        self.assertTrue(set(X.index).isdisjoint(self.partition.X_test.index))
        self.assertEqual(train.call_count, 1)

    def test_changed_partition_fingerprints_start_no_worker(self):
        for name in ("X_development", "X_test", "y_development", "y_test"):
            with self.subTest(name=name):
                original = getattr(self.partition, name).copy(deep=True)
                values = getattr(self.partition, name)
                if isinstance(values, pd.DataFrame):
                    values.iloc[0, 0] += 100
                else:
                    values.iloc[0] = 1 - values.iloc[0]
                try:
                    with patch.object(final_worker.mp, "get_context") as context:
                        with self.assertRaisesRegex(ValueError, "fingerprint"):
                            self.evaluate()
                    context.assert_not_called()
                finally:
                    values.iloc[:] = original.to_numpy()

    def test_overlapping_rows_start_no_worker(self):
        overlapping = DevelopmentTestSplit(
            X_development=self.partition.X_development,
            y_development=self.partition.y_development,
            X_test=self.partition.X_development.iloc[:4].copy(),
            y_test=self.partition.y_development.iloc[:4].copy(),
        )
        with patch.object(final_worker.mp, "get_context") as context:
            with self.assertRaisesRegex(ValueError, "overlap"):
                final_worker.evaluate_final_with_timeout(
                    self.specification, overlapping,
                    numeric_columns=["value"], categorical_columns=[],
                    expected_fingerprints=fingerprint_partitions(overlapping),
                    timeout_seconds=30,
                )
        context.assert_not_called()

    def test_invalid_timeouts_and_features_start_no_worker(self):
        with patch.object(final_worker.mp, "get_context") as context:
            for timeout in (0, -1, True, "30", float("nan"), float("inf")):
                with self.subTest(timeout=timeout):
                    with self.assertRaises(ValueError):
                        self.evaluate(timeout_seconds=timeout)
            for columns in ([], ["missing"], ["value", "value"]):
                with self.subTest(columns=columns):
                    with self.assertRaises(ValueError):
                        self.evaluate(numeric_columns=columns)
            with self.assertRaises(ValueError):
                self.evaluate(expected_fingerprints={})
        context.assert_not_called()

    def test_timeout_leaves_no_new_live_child(self):
        before = {child.pid for child in mp.active_children()}
        with self.assertRaises(TimeoutError):
            self.evaluate(timeout_seconds=0.000001)
        after = {child.pid for child in mp.active_children()}
        self.assertTrue(after.issubset(before))

    def test_cleanup_escalates_to_kill_when_termination_is_insufficient(self):
        process = Mock()
        process.is_alive.side_effect = [True, True]
        final_worker._stop_worker(process)
        process.terminate.assert_called_once()
        process.kill.assert_called_once()
        self.assertEqual(process.join.call_args_list[0].args, (2,))
        self.assertEqual(process.join.call_args_list[1].args, ())

    def test_child_failure_is_sanitized_and_connection_is_closed(self):
        connection = Mock()
        with patch.object(
            final_worker, "evaluate_final_classification",
            side_effect=RuntimeError("private-data-value"),
        ):
            final_worker._evaluate_final_child(
                connection, self.specification, self.partition, ["value"], [],
            )
        connection.send.assert_called_once_with({"status": "failed"})
        connection.close.assert_called_once()
        self.assertNotIn("private-data-value", repr(connection.send.call_args))


if __name__ == "__main__":
    unittest.main()
