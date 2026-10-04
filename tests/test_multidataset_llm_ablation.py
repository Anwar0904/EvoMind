import contextlib
from copy import deepcopy
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import benchmark_llm_search_ablation as benchmark

ROOT = Path(__file__).resolve().parents[1]


class MultidatasetLLMAblationTests(unittest.TestCase):
    def args(self, *extra):
        return benchmark.parse_args([
            "--datasets", "iris", "--seeds", "17", "23",
            "--duplicate-policy", "unique_features", *extra,
        ])

    def test_whole_fit_budget_is_rejected_before_execution(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                self.args("--total-max-evaluations", "23")

    def test_whole_call_budget_is_rejected_before_execution(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                self.args("--total-max-llm-calls", "1")

    def test_invalid_controls_are_rejected(self):
        invalid = [
            ["--seeds", "17", "17"],
            ["--seeds", "-1", "23"],
            ["--datasets", "iris", "iris"],
            ["--max-evaluations", "0"],
            ["--max-llm-calls", "0"],
            ["--timeout", "nan"],
            ["--timeout", "0"],
            ["--model", " "],
        ]
        for controls in invalid:
            with self.subTest(controls=controls):
                with contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit):
                        self.args(*controls)

    def test_default_iris_review_starts_no_search_or_provider(self):
        args = self.args("--duplicate-policy", "reject")
        with patch.object(benchmark, "run_random_search") as random:
            with patch.object(benchmark, "run_population_search") as evolution:
                with patch.object(benchmark, "create_llm_client") as provider:
                    with self.assertRaisesRegex(ValueError, "requires review"):
                        benchmark.run_benchmark(args)
        random.assert_not_called()
        evolution.assert_not_called()
        provider.assert_not_called()

    def test_later_preflight_failure_starts_no_search(self):
        args = self.args()
        with patch.object(
            benchmark, "assess_classification_dataset",
            side_effect=[
                {"status": "eligible_for_search"},
                {"status": "review_required"},
            ],
        ):
            with patch.object(benchmark, "run_random_search") as random:
                with patch.object(benchmark, "run_population_search") as evolution:
                    with patch.object(benchmark, "create_llm_client") as provider:
                        with self.assertRaisesRegex(ValueError, "requires review"):
                            benchmark.run_benchmark(args)
        random.assert_not_called()
        evolution.assert_not_called()
        provider.assert_not_called()

    def test_summaries_pair_each_baseline_and_separate_datasets(self):
        cases = [
            {"dataset": "iris", "best_f1_macro": {
                "random": 0.5, "mutation_only": 0.75, "llm_guided": 0.75}},
            {"dataset": "iris", "best_f1_macro": {
                "random": 0.75, "mutation_only": None, "llm_guided": 0.5}},
            {"dataset": "wine", "best_f1_macro": {
                "random": 0.5, "mutation_only": 0.5, "llm_guided": 0.75}},
        ]
        original = deepcopy(cases)
        summaries = benchmark.summarize(cases)
        first, second = summaries[:2]
        self.assertEqual(first["paired_runs"], 2)
        self.assertEqual(first["mean_llm_minus_baseline"], 0.0)
        self.assertEqual(first["llm_wins"], 1)
        self.assertEqual(first["baseline_wins"], 1)
        self.assertEqual(second["paired_runs"], 1)
        self.assertEqual(second["excluded_runs"], 1)
        self.assertEqual(second["ties"], 1)
        self.assertIsNone(second["sample_std_delta"])
        self.assertEqual(summaries[2]["dataset"], "wine")
        self.assertEqual(cases, original)

    def test_missing_champions_produce_null_summary(self):
        summaries = benchmark.summarize([{
            "dataset": "iris",
            "best_f1_macro": dict.fromkeys(benchmark.STRATEGIES),
        }])
        for summary in summaries:
            self.assertEqual(summary["paired_runs"], 0)
            self.assertEqual(summary["excluded_runs"], 1)
            self.assertIsNone(summary["mean_llm_minus_baseline"])
            self.assertIsNone(summary["sample_std_delta"])

    def _assert_three_arms_share_controls(self, args):
        random_result = {
            "total_evaluations": 4, "best_metrics": {"f1_macro": 0.75},
        }
        evolutionary_result = {
            "total_evaluations": 3,
            "survivors": [{"metrics": {"f1_macro": 0.75}}],
        }
        clients = [
            SimpleNamespace(model_calls=1, calls=[
                {"model_called": True, "duration_seconds": 2.0}
            ])
            for _ in args.seeds
        ]
        original_directory = Path.cwd()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            contracts = root / "contracts/examples"
            contracts.mkdir(parents=True)
            (contracts / "pipeline.v1.json").write_bytes(
                (ROOT / "contracts/examples/pipeline.v1.json").read_bytes()
            )
            try:
                os.chdir(root)
                with contextlib.ExitStack() as stack:
                    random = stack.enter_context(patch.object(
                        benchmark, "run_random_search",
                        side_effect=lambda *a, **k: deepcopy(random_result),
                    ))
                    evolution = stack.enter_context(patch.object(
                        benchmark, "run_population_search",
                        side_effect=lambda *a, **k: deepcopy(evolutionary_result),
                    ))
                    provider = stack.enter_context(
                        patch.object(benchmark, "create_llm_client")
                    )
                    wrapper = stack.enter_context(patch.object(
                        benchmark, "GridBoundedBenchmarkClient",
                        side_effect=clients,
                    ))
                    provenance_snapshot = {
                        "schema_version": "1.0",
                        "model_identity": {"status": "unavailable"},
                    }
                    provenance = stack.enter_context(patch.object(
                        benchmark, "collect_provider_runtime_provenance",
                        side_effect=lambda *a, **k: deepcopy(provenance_snapshot),
                    ))
                    stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
                    report = benchmark.run_benchmark(args)
                self.assertEqual(provider.call_count, 1)
                self.assertEqual(provenance.call_count, 1)
                for call in provenance.call_args_list:
                    self.assertIs(call.args[0], provider.return_value)
                for call in provider.call_args_list:
                    self.assertIsNone(call.kwargs["generation_options"])
                for case in report["cases"]:
                    self.assertEqual(
                        case["llm"]["runtime_provenance"],
                        provenance_snapshot,
                    )
                self.assertEqual(wrapper.call_count, 2)
                self.assertEqual(report["actual_fit_evaluations"], 20)
                self.assertEqual(report["actual_model_calls"], 2)
                self.assertFalse(report["promotion_allowed"])
                saved = list(root.glob(
                    "artifacts/evaluations/multidataset_llm_ablations/*/summary.json"
                ))
                self.assertEqual(len(saved), 1)
                self.assertEqual(
                    json.loads(saved[0].read_text(encoding="utf-8")), report
                )
                for index, seed in enumerate(args.seeds):
                    random_call = random.call_args_list[index]
                    mutation = evolution.call_args_list[index * 2]
                    guided = evolution.call_args_list[index * 2 + 1]
                    self.assertIsNone(mutation.kwargs["llm_client"])
                    self.assertIs(guided.kwargs["llm_client"], clients[index])
                    for key in (
                        "numeric_columns", "categorical_columns",
                        "validation_fraction", "random_seed",
                        "timeout_seconds", "max_evaluations",
                        "search_timeout_seconds",
                    ):
                        self.assertEqual(
                            random_call.kwargs[key], mutation.kwargs[key]
                        )
                        self.assertEqual(
                            mutation.kwargs[key], guided.kwargs[key]
                        )
                    if args.search_space == "mixed":
                        space = random_call.kwargs["search_space"]
                        self.assertEqual(space, mutation.kwargs["search_space"])
                        self.assertEqual(space, guided.kwargs["search_space"])
                        self.assertEqual(
                            space, wrapper.call_args_list[index].kwargs["search_space"],
                        )
                        self.assertEqual(
                            mutation.args[0], space["reference_pipelines"],
                        )
                        self.assertEqual(guided.args[0], mutation.args[0])
                        self.assertEqual(
                            report["cases"][index]["initial_parents"],
                            mutation.args[0],
                        )
                        self.assertEqual(
                            report["cases"][index]["search_space"],
                            report["search_space"],
                        )
                        self.assertEqual(report["search_space_mode"], "mixed")
                    self.assertEqual(random_call.kwargs["sampling_seed"], seed)
                    self.assertEqual(len(random_call.args[1]), 119)
                    self.assertEqual(report["cases"][index]["reserved_test_rows"], 30)
            finally:
                os.chdir(original_directory)

    def test_explicit_generation_options_are_parsed(self):
        args = benchmark.parse_args([
            "--generation-options",
            '{"temperature": 0, "seed": 17, "num_predict": 512}',
        ])
        self.assertEqual(args.generation_options, {
            "temperature": 0, "seed": 17, "num_predict": 512,
        })

    def test_invalid_generation_options_start_no_provider(self):
        with patch.object(benchmark, "create_llm_client") as provider:
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as caught:
                    benchmark.parse_args([
                        "--generation-options", '{"temperature": true}',
                    ])
        self.assertEqual(caught.exception.code, 2)
        provider.assert_not_called()

    def test_hosted_model_is_required_and_controls_are_explicit(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                benchmark.parse_args(["--provider", "openai"])
            with self.assertRaises(SystemExit):
                benchmark.parse_args([
                    "--provider", "anthropic", "--model", "test-model",
                    "--generation-options", '{"seed": 17}',
                ])
        args = benchmark.parse_args([
            "--provider", "openai", "--model", "test-model",
            "--max-output-tokens", "512",
        ])
        self.assertEqual(args.provider, "openai")
        self.assertEqual(args.model, "test-model")
        self.assertEqual(args.max_output_tokens, 512)

    def test_missing_credentials_start_no_search(self):
        args = self.args()
        with patch.object(
            benchmark, "create_llm_client",
            side_effect=ValueError("Missing credential: OPENAI_API_KEY."),
        ):
            with patch.object(benchmark, "run_random_search") as random:
                with patch.object(benchmark, "run_population_search") as evolution:
                    with self.assertRaisesRegex(ValueError, "Missing credential"):
                        benchmark.run_benchmark(args)
        random.assert_not_called()
        evolution.assert_not_called()


    def test_three_arms_share_controls_and_saved_counts_match(self):
        self._assert_three_arms_share_controls(self.args())

    def test_mixed_arms_share_grid_references_and_saved_identity(self):
        self._assert_three_arms_share_controls(
            self.args("--search-space", "mixed"),
        )

    def test_mixed_space_requires_budget_for_both_references(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                self.args("--search-space", "mixed", "--max-evaluations", "1")




if __name__ == "__main__":
    unittest.main()
