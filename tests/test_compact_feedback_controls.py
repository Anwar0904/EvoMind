from copy import deepcopy
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pandas as pd

from backend.evolution.csv_search import run_csv_classification_search
from scripts import benchmark_llm_search_ablation as benchmark
from scripts import demo_csv_search


ROOT = Path(__file__).resolve().parents[1]


class CompactFeedbackControlTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "input.csv"
        rows = ["amount,region,target"] + [
            f"{index},region_{index % 3},class_{index % 2}"
            for index in range(40)
        ]
        self.path.write_text(chr(10).join(rows) + chr(10), encoding="utf-8")
        self.reference = json.loads(
            (ROOT / "contracts/examples/pipeline.v1.json").read_text(
                encoding="utf-8"
            )
        )
        self.reference["model"]["hyperparameters"]["max_iter"] = 5000

    def test_csv_forwards_and_records_compact_format(self):
        bounded = SimpleNamespace(model_calls=0, calls=[])
        returned = {"total_evaluations": 2, "llm_feedback_format": "compact"}
        with (
            patch(
                "backend.evolution.csv_search.GridBoundedBenchmarkClient",
                return_value=bounded,
            ),
            patch(
                "backend.evolution.csv_search.run_population_search",
                return_value=returned,
            ) as search,
        ):
            report = run_csv_classification_search(
                self.path, self.reference, target_column="target",
                numeric_columns=["amount"], strategy="llm_guided",
                llm_client=SimpleNamespace(generate=lambda *args, **kwargs: None),
                llm_feedback_format="compact",
            )
        self.assertEqual(search.call_args.kwargs["llm_feedback_format"], "compact")
        self.assertEqual(report["controls"]["llm_feedback_format"], "compact")
        self.assertEqual(report["result"]["llm_feedback_format"], "compact")

    def test_invalid_or_non_guided_csv_format_starts_no_preparation(self):
        for strategy, feedback_format in (
            ("random", "compact"),
            ("mutation_only", "compact"),
            ("llm_guided", "unknown"),
            ("llm_guided", True),
        ):
            with self.subTest(strategy=strategy, feedback_format=feedback_format):
                with patch(
                    "backend.evolution.csv_search.prepare_classification_csv"
                ) as preparation:
                    with self.assertRaises(ValueError):
                        run_csv_classification_search(
                            self.path, self.reference, target_column="target",
                            numeric_columns=["amount"], strategy=strategy,
                            llm_feedback_format=feedback_format,
                        )
                preparation.assert_not_called()

    def test_csv_cli_rejects_compact_non_guided_before_client_creation(self):
        with (
            patch.object(demo_csv_search, "create_llm_client") as provider,
            patch.object(demo_csv_search, "run_csv_classification_search") as search,
        ):
            with self.assertRaises(SystemExit) as error:
                demo_csv_search.main([
                    "--csv", str(self.path), "--target", "target",
                    "--strategy", "mutation_only",
                    "--llm-feedback-format", "compact",
                ])
        self.assertEqual(error.exception.code, 2)
        provider.assert_not_called()
        search.assert_not_called()

    def test_benchmark_forwards_compact_only_to_guided_arm_and_labels_variant(self):
        args = benchmark.parse_args([
            "--datasets", "wine", "--llm-feedback-format", "compact",
        ])
        args.datasets = ["fixture"]
        dataset = SimpleNamespace(
            data=pd.DataFrame({"amount": [float(i) for i in range(40)]}),
            target=pd.Series([i % 2 for i in range(40)], name="target"),
        )
        random_result = {
            "total_evaluations": 2, "best_pipeline": deepcopy(self.reference),
            "best_metrics": {"accuracy": 0.5, "f1_macro": 0.5},
        }

        def population(*args, **kwargs):
            result = {
                "total_evaluations": 2,
                "best_pipeline": deepcopy(self.reference),
                "survivors": [{
                    "pipeline": deepcopy(self.reference),
                    "metrics": {"accuracy": 0.5, "f1_macro": 0.5},
                }],
            }
            if "llm_feedback_format" in kwargs:
                result["llm_feedback_format"] = kwargs["llm_feedback_format"]
            return result

        contract = Path(self.directory.name) / "contracts/examples/pipeline.v1.json"
        contract.parent.mkdir(parents=True)
        contract.write_text(json.dumps(self.reference), encoding="utf-8")
        previous_directory = os.getcwd()
        try:
            os.chdir(self.directory.name)
            with (
                patch.dict(benchmark.LOADERS, {"fixture": lambda **kwargs: dataset}),
                patch.object(
                    benchmark, "assess_classification_dataset",
                    return_value={"status": "eligible_for_search"},
                ),
                patch.object(benchmark, "create_llm_client", return_value=SimpleNamespace()),
                patch.object(
                    benchmark, "collect_provider_runtime_provenance", return_value={},
                ),
                patch.object(
                    benchmark, "GridBoundedBenchmarkClient",
                    return_value=SimpleNamespace(model_calls=0, calls=[]),
                ),
                patch.object(
                    benchmark, "run_random_search", return_value=random_result,
                ) as random_search,
                patch.object(
                    benchmark, "run_population_search", side_effect=population,
                ) as population_search,
                patch.object(benchmark, "save_json"),
            ):
                report = benchmark.run_benchmark(args)
        finally:
            os.chdir(previous_directory)

        for call in random_search.call_args_list:
            self.assertNotIn("llm_feedback_format", call.kwargs)
        for index, call in enumerate(population_search.call_args_list):
            if index % 2 == 0:
                self.assertNotIn("llm_feedback_format", call.kwargs)
            else:
                self.assertEqual(call.kwargs["llm_feedback_format"], "compact")
        self.assertEqual(report["llm_feedback_format"], "compact")
        self.assertTrue(report["guidance_variant"].endswith("_compact_feedback_v1"))
        for case in report["cases"]:
            self.assertEqual(case["llm"]["feedback_format"], "compact")

    def test_invalid_benchmark_format_starts_no_dataset_or_provider_work(self):
        args = benchmark.parse_args(["--datasets", "wine"])
        args.llm_feedback_format = "unknown"
        with (
            patch.dict(benchmark.LOADERS, {"wine": unittest.mock.Mock()}),
            patch.object(benchmark, "create_llm_client") as provider,
        ):
            loader = benchmark.LOADERS["wine"]
            with self.assertRaises(ValueError):
                benchmark.run_benchmark(args)
            loader.assert_not_called()
            provider.assert_not_called()


if __name__ == "__main__":
    unittest.main()
