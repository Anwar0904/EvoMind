from copy import deepcopy
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pandas as pd

import test_feedback_guidance_integration as guidance_fixture
import test_csv_final_inputs as csv_fixture
from backend.evolution.guidance_records import validate_guidance_history
from backend.evolution.csv_search import run_csv_classification_search
from scripts import benchmark_llm_search_ablation as benchmark


class GuidanceRecordTests(unittest.TestCase):
    setUp = guidance_fixture.FeedbackGuidanceIntegrationTests.setUp
    population = guidance_fixture.FeedbackGuidanceIntegrationTests.population
    evaluate = guidance_fixture.FeedbackGuidanceIntegrationTests.evaluate
    search = guidance_fixture.FeedbackGuidanceIntegrationTests.search

    def configuration(self):
        return {
            "llm_scheduling": "after_measured_feedback",
            "max_evaluations": 5,
            "max_generations": 3,
        }

    def test_valid_schedule_matches_prior_evidence(self):
        result = self.search()
        original = deepcopy(result)
        validate_guidance_history(self.configuration(), result)
        self.assertEqual(result, original)

    def test_failed_proposal_release_is_validated(self):
        self.client.fail = True
        validate_guidance_history(self.configuration(), self.search())

    def test_changed_measurements_or_reservation_are_rejected(self):
        result = self.search()
        evidence = deepcopy(result)
        evidence["history"][1]["guidance_schedule"]["inputs"]["measured_count"] = 99
        reservation = deepcopy(result)
        reservation["history"][1]["guidance_schedule"]["reserved_descendant_evaluations"] = 0
        missing = deepcopy(result)
        del missing["history"][1]["guidance_schedule"]["inputs"]
        for changed in (evidence, reservation, missing):
            with self.assertRaises(ValueError):
                validate_guidance_history(self.configuration(), changed)

    def test_removed_policy_cannot_disguise_guided_history(self):
        result = self.search()
        del result["llm_scheduling"]
        with self.assertRaises(ValueError):
            validate_guidance_history({}, result)

    def test_unscheduled_attempt_and_excess_fits_are_rejected(self):
        result = self.search()
        early = deepcopy(result)
        early["history"][0]["llm_attempts"] = [{
            "parent_index": 0, "status": "failed",
            "error_type": "RuntimeError",
        }]
        excess = deepcopy(result)
        excess["history"][1]["new_evaluations"] = 3
        for changed in (early, excess):
            with self.assertRaises(ValueError):
                validate_guidance_history(self.configuration(), changed)

    def test_changed_configuration_caps_are_rejected(self):
        result = self.search()
        for field, value in (("max_evaluations", 6), ("max_generations", 4)):
            configuration = self.configuration()
            configuration[field] = value
            with self.assertRaises(ValueError):
                validate_guidance_history(configuration, result)

    def test_legacy_history_remains_valid(self):
        result = self.search(llm_scheduling="legacy")
        validate_guidance_history({}, result)


class SchedulingControlTests(unittest.TestCase):
    setUp = csv_fixture.CSVFinalInputTests.setUp

    def test_csv_forwards_policy_and_records_it(self):
        reference = deepcopy(self.report["result"]["best_pipeline"])
        client = SimpleNamespace(generate=lambda *args, **kwargs: None)
        bounded = SimpleNamespace(model_calls=0, calls=[])
        returned = {
            "total_evaluations": 2,
            "llm_scheduling": "after_measured_feedback",
        }
        with patch(
            "backend.evolution.csv_search.GridBoundedBenchmarkClient",
            return_value=bounded,
        ):
            with patch(
                "backend.evolution.csv_search.run_population_search",
                return_value=returned,
            ) as search:
                report = run_csv_classification_search(
                    self.path, reference,
                    target_column="target", numeric_columns=["amount"],
                    strategy="llm_guided", llm_client=client,
                    llm_scheduling="after_measured_feedback",
                )
        self.assertEqual(
            search.call_args.kwargs["llm_scheduling"], "after_measured_feedback"
        )
        self.assertEqual(
            report["controls"]["llm_scheduling"], "after_measured_feedback"
        )
        self.assertEqual(report["result"]["llm_scheduling"], "after_measured_feedback")

    def test_non_guided_csv_policy_starts_no_preparation(self):
        reference = deepcopy(self.report["result"]["best_pipeline"])
        for strategy in ("random", "mutation_only"):
            with patch(
                "backend.evolution.csv_search.prepare_classification_csv"
            ) as preparation:
                with self.assertRaises(ValueError):
                    run_csv_classification_search(
                        self.path, reference,
                        target_column="target", numeric_columns=["amount"],
                        strategy=strategy,
                        llm_scheduling="after_measured_feedback",
                    )
            preparation.assert_not_called()

    def test_benchmark_forwards_policy_only_to_guided_arm(self):
        args = benchmark.parse_args([
            "--datasets", "wine",
            "--llm-scheduling", "after_measured_feedback",
        ])
        args.datasets = ["fixture"]
        reference = deepcopy(self.report["result"]["best_pipeline"])
        dataset = SimpleNamespace(
            data=pd.DataFrame({"amount": [float(i) for i in range(40)]}),
            target=pd.Series([i % 2 for i in range(40)], name="target"),
        )
        provider = SimpleNamespace()
        bounded = SimpleNamespace(model_calls=0, calls=[])
        random_result = {
            "total_evaluations": 2, "best_pipeline": reference,
            "best_metrics": {"accuracy": 0.5, "f1_macro": 0.5},
        }

        def population(*args, **kwargs):
            result = {
                "total_evaluations": 2,
                "best_pipeline": deepcopy(reference),
                "survivors": [{
                    "pipeline": deepcopy(reference),
                    "metrics": {"accuracy": 0.5, "f1_macro": 0.5},
                }],
            }
            if "llm_scheduling" in kwargs:
                result["llm_scheduling"] = kwargs["llm_scheduling"]
            return result

        contract = Path(self.directory.name) / "contracts/examples/pipeline.v1.json"
        contract.parent.mkdir(parents=True)
        contract.write_text(json.dumps(reference), encoding="utf-8")
        original_directory = os.getcwd()
        try:
            os.chdir(self.directory.name)
            with (
                patch.dict(benchmark.LOADERS, {"fixture": lambda **kwargs: dataset}),
                patch.object(
                    benchmark, "assess_classification_dataset",
                    return_value={"status": "eligible_for_search"},
                ),
                patch.object(benchmark, "create_llm_client", return_value=provider),
                patch.object(
                    benchmark, "collect_provider_runtime_provenance",
                    return_value={},
                ),
                patch.object(
                    benchmark, "GridBoundedBenchmarkClient", return_value=bounded,
                ),
                patch.object(
                    benchmark, "run_random_search",
                    return_value=deepcopy(random_result),
                ) as random_search,
                patch.object(
                    benchmark, "run_population_search", side_effect=population,
                ) as population_search,
                patch.object(benchmark, "save_json"),
            ):
                report = benchmark.run_benchmark(args)
        finally:
            os.chdir(original_directory)

        for call in random_search.call_args_list:
            self.assertNotIn("llm_scheduling", call.kwargs)
        for index, call in enumerate(population_search.call_args_list):
            if index % 2 == 0:
                self.assertNotIn("llm_scheduling", call.kwargs)
            else:
                self.assertEqual(
                    call.kwargs["llm_scheduling"], "after_measured_feedback"
                )
        self.assertEqual(report["llm_scheduling"], "after_measured_feedback")
        for case in report["cases"]:
            self.assertEqual(
                case["llm"]["scheduling_policy"], "after_measured_feedback"
            )


if __name__ == "__main__":
    unittest.main()
