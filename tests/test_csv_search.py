import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd

from backend.ai.benchmark_client import LLMCallBudgetExceeded
from backend.data.csv_preparation import prepare_classification_csv
from backend.evolution import csv_search


ROOT = Path(__file__).resolve().parents[1]


class CSVSearchTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "sample.csv"
        rows = [
            f"{index},{'north' if index % 3 else 'south'},{index % 2}"
            for index in range(40)
        ]
        self.path.write_text(
            "amount,region,target\n" + "\n".join(rows) + "\n",
            encoding="utf-8",
        )
        self.reference = json.loads(
            (ROOT / "contracts/examples/pipeline.v1.json").read_text(
                encoding="utf-8"
            )
        )
        self.reference["model"]["hyperparameters"]["max_iter"] = 5000

    def run_search(self, **options):
        settings = {
            "target_column": "target",
            "numeric_columns": ["amount"],
            "max_evaluations": 2,
        }
        settings.update(options)
        return csv_search.run_csv_classification_search(
            self.path, self.reference, **settings
        )

    def test_all_strategies_receive_only_development_rows(self):
        prepared = prepare_classification_csv(
            self.path, target_column="target", numeric_columns=["amount"]
        )
        original_reference = deepcopy(self.reference)
        source_bytes = self.path.read_bytes()
        for strategy in ("random", "mutation_only", "llm_guided"):
            with self.subTest(strategy=strategy):
                provider = Mock()
                with patch.object(
                    csv_search, "run_random_search",
                    return_value={"total_evaluations": 2},
                ) as random:
                    with patch.object(
                        csv_search, "run_population_search",
                        return_value={"total_evaluations": 2},
                    ) as evolution:
                        report = self.run_search(
                            strategy=strategy,
                            llm_client=provider if strategy == "llm_guided" else None,
                        )
                called = random if strategy == "random" else evolution
                unused = evolution if strategy == "random" else random
                unused.assert_not_called()
                X, y = called.call_args.args[1:3]
                pd.testing.assert_frame_equal(X, prepared.X_development)
                pd.testing.assert_series_equal(y, prepared.y_development)
                self.assertTrue(set(X.index).isdisjoint(prepared.X_test.index))
                self.assertEqual(called.call_args.kwargs["numeric_columns"], ["amount"])
                self.assertEqual(called.call_args.kwargs["categorical_columns"], ["region"])
                self.assertEqual(called.call_args.kwargs["max_evaluations"], 2)
                self.assertEqual(
                    called.call_args.kwargs["search_space"]["candidate_count"], 668
                )
                self.assertEqual(report["actual_fit_evaluations"], 2)
                self.assertEqual(report["reserved_test_evaluation"], "not_performed")
                self.assertFalse(report["promotion_allowed"])
                provider.generate.assert_not_called()
                json.dumps(report, allow_nan=False)
        self.assertEqual(self.reference, original_reference)
        self.assertEqual(self.path.read_bytes(), source_bytes)

    def test_blocked_and_review_required_data_start_no_search_or_provider(self):
        for feature in ("copy", "identifier"):
            rows = [
                f"{index},{index % 2 if feature == 'copy' else 'id_' + str(index)},{index % 2}"
                for index in range(40)
            ]
            self.path.write_text(
                f"amount,{feature},target\n" + "\n".join(rows) + "\n",
                encoding="utf-8",
            )
            for strategy in ("random", "mutation_only", "llm_guided"):
                with self.subTest(feature=feature, strategy=strategy):
                    provider = Mock()
                    with patch.object(csv_search, "run_random_search") as random:
                        with patch.object(csv_search, "run_population_search") as evolution:
                            with patch.object(csv_search, "GridBoundedBenchmarkClient") as wrapper:
                                with self.assertRaisesRegex(ValueError, "requires review"):
                                    self.run_search(
                                        strategy=strategy,
                                        llm_client=provider if strategy == "llm_guided" else None,
                                    )
                    random.assert_not_called()
                    evolution.assert_not_called()
                    wrapper.assert_not_called()
                    provider.generate.assert_not_called()

    def test_guided_calls_are_metered_and_capped(self):
        provider = Mock()
        provider.generate.return_value = json.dumps(self.reference)

        def search(*args, **kwargs):
            client = kwargs["llm_client"]
            client.generate("Return a pipeline", schema={"type": "object"})
            with self.assertRaises(LLMCallBudgetExceeded):
                client.generate("Return another", schema={"type": "object"})
            return {"total_evaluations": 2}

        with patch.object(csv_search, "run_population_search", side_effect=search):
            report = self.run_search(strategy="llm_guided", llm_client=provider)
        self.assertEqual(provider.generate.call_count, 1)
        self.assertEqual(report["actual_model_calls"], 1)
        self.assertEqual(report["llm"]["max_calls"], 1)
        self.assertEqual(
            [call["model_called"] for call in report["llm"]["calls"]],
            [True, False],
        )

    def test_invalid_controls_start_no_preparation(self):
        invalid = (
            {"strategy": "unknown"},
            {"max_evaluations": 1}, {"max_evaluations": True},
            {"max_evaluations": 1001}, {"sampling_seed": -1},
            {"timeout_seconds": 0}, {"search_timeout_seconds": float("nan")},
            {"max_call_seconds": True}, {"max_llm_calls": 0},
            {"strategy": "llm_guided"},
            {"llm_client": Mock()},
        )
        with patch.object(csv_search, "prepare_classification_csv") as prepare:
            for options in invalid:
                with self.subTest(options=options):
                    with self.assertRaises(ValueError):
                        self.run_search(**options)
        prepare.assert_not_called()

    def test_invalid_returned_fit_counts_are_rejected(self):
        for count in (-1, 3, True, 1.5):
            with self.subTest(count=count):
                with patch.object(
                    csv_search, "run_population_search",
                    return_value={"total_evaluations": count},
                ):
                    with self.assertRaisesRegex(ValueError, "fit count"):
                        self.run_search()

    def test_result_snapshot_is_independent(self):
        result = {"total_evaluations": 2, "history": []}
        with patch.object(
            csv_search, "run_population_search", return_value=result
        ):
            report = self.run_search()
        result["history"].append({"changed": True})
        self.assertEqual(report["result"]["history"], [])
        report["result"]["total_evaluations"] = 999
        self.assertEqual(result["total_evaluations"], 2)


if __name__ == "__main__":
    unittest.main()
