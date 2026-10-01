import json
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from backend.evaluation.provenance import (
    evaluate_verified_final_classification,
    fingerprint_partitions,
    verify_partition_fingerprints,
)
from backend.evaluation.test_partition import reserve_classification_test_set
from backend.evolution.records import build_search_record


EXAMPLE_PATH = (
    Path(__file__).resolve().parents[1]
    / "contracts"
    / "examples"
    / "pipeline.v1.json"
)


class DataProvenanceTests(unittest.TestCase):
    def setUp(self):
        X = pd.DataFrame({"value": range(100)}, index=range(1000, 1100))
        y = pd.Series([0, 1] * 50, index=X.index, name="target")
        self.partition = reserve_classification_test_set(X, y)
        self.fingerprints = fingerprint_partitions(self.partition)
        self.pipeline = json.loads(EXAMPLE_PATH.read_text())
        entry = {
            "pipeline": deepcopy(self.pipeline),
            "metrics": {"accuracy": 0.8, "f1_macro": 0.8},
            "converged": True,
            "warnings": [],
        }
        result = {
            "best_pipeline": deepcopy(self.pipeline),
            "survivors": [deepcopy(entry)],
            "history": [{
                "generation": 1,
                "parents": [deepcopy(self.pipeline)],
                "llm_attempts": [],
                "new_evaluations": 1,
                "total_evaluations": 1,
                "population": {"ranked": [deepcopy(entry)], "failures": []},
                "survivors": [deepcopy(entry)],
            }],
            "total_evaluations": 1,
            "stop_reason": "max_generations",
            "duration_seconds": 0.5,
        }
        self.search = build_search_record(
            result,
            dataset_version_id="development-v1",
            evaluation_protocol_id="validation-v1",
            configuration={"data_fingerprints": self.fingerprints},
        )

    def evaluate(self, partition=None, record=None):
        return evaluate_verified_final_classification(
            self.search if record is None else record,
            self.partition if partition is None else partition,
            numeric_columns=["value"],
            categorical_columns=[],
        )

    def test_unchanged_partitions_match(self):
        verify_partition_fingerprints(self.partition, self.fingerprints)
        verify_partition_fingerprints(
            deepcopy(self.partition), deepcopy(self.fingerprints)
        )

    @patch("backend.evaluation.provenance.evaluate_final_classification")
    def test_verified_evaluation_uses_recorded_winner(self, evaluate):
        evaluate.return_value = {"test_metrics": {"f1_macro": 0.8}}
        result = self.evaluate()

        self.assertEqual(result, evaluate.return_value)
        self.assertEqual(evaluate.call_args.args[0], self.pipeline)
        self.assertIs(evaluate.call_args.args[1], self.partition)
        self.assertEqual(evaluate.call_count, 1)

    @patch("backend.evaluation.provenance.evaluate_final_classification")
    def test_changed_features_block_evaluation(self, evaluate):
        for name in ("development", "test"):
            changed = deepcopy(self.partition)
            frame = getattr(changed, f"X_{name}")
            frame.iloc[0, 0] = -999

            with self.subTest(partition=name):
                with self.assertRaisesRegex(ValueError, name):
                    self.evaluate(partition=changed)

        evaluate.assert_not_called()

    @patch("backend.evaluation.provenance.evaluate_final_classification")
    def test_changed_labels_block_evaluation(self, evaluate):
        changed = deepcopy(self.partition)
        changed.y_test.iloc[0] = 1 - changed.y_test.iloc[0]

        with self.assertRaisesRegex(ValueError, "test"):
            self.evaluate(partition=changed)
        evaluate.assert_not_called()

    @patch("backend.evaluation.provenance.evaluate_final_classification")
    def test_changed_row_order_blocks_evaluation(self, evaluate):
        from backend.evaluation.test_partition import DevelopmentTestSplit

        changed = DevelopmentTestSplit(
            X_development=self.partition.X_development,
            y_development=self.partition.y_development,
            X_test=self.partition.X_test.iloc[::-1],
            y_test=self.partition.y_test.iloc[::-1],
        )
        with self.assertRaisesRegex(ValueError, "test"):
            self.evaluate(partition=changed)
        evaluate.assert_not_called()

    @patch("backend.evaluation.provenance.evaluate_final_classification")
    def test_missing_fingerprints_block_verified_evaluation(self, evaluate):
        record = deepcopy(self.search)
        del record["configuration"]["data_fingerprints"]

        with self.assertRaisesRegex(ValueError, "fingerprints"):
            self.evaluate(record=record)
        evaluate.assert_not_called()



    def test_verified_model_return_preserves_evaluator_objects(self):
        from unittest.mock import patch
        from backend.evaluation.provenance import (
            evaluate_verified_final_classification_with_model,
        )

        report = {"test_metrics": {"accuracy": 0.8, "f1_macro": 0.8}}
        model = object()
        with patch(
            "backend.evaluation.provenance."
            "evaluate_final_classification_with_model",
            return_value=(report, model),
        ) as evaluate:
            actual_report, actual_model = (
                evaluate_verified_final_classification_with_model(
                    self.search,
                    self.partition,
                    numeric_columns=["value"],
                    categorical_columns=[],
                )
            )

        self.assertIs(actual_report, report)
        self.assertIs(actual_model, model)
        evaluate.assert_called_once()
        self.assertEqual(
            evaluate.call_args.args[0],
            self.search["result"]["best_pipeline"],
        )

    def test_changed_data_blocks_model_return_before_training(self):
        from copy import deepcopy
        from unittest.mock import patch
        from backend.evaluation.provenance import (
            evaluate_verified_final_classification_with_model,
        )

        changed = deepcopy(self.partition)
        changed.X_test.iloc[0, 0] = -9999
        with patch(
            "backend.evaluation.provenance."
            "evaluate_final_classification_with_model"
        ) as evaluate:
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                evaluate_verified_final_classification_with_model(
                    self.search,
                    changed,
                    numeric_columns=["value"],
                    categorical_columns=[],
                )
        evaluate.assert_not_called()


if __name__ == "__main__":
    unittest.main()
