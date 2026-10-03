from copy import deepcopy
import json
import unittest
from unittest.mock import patch

import test_experiment_planner as planner_tests

from backend.agents.repeated_comparison_evaluation import (
    evaluate_repeated_comparisons,
)


class RepeatedComparisonEvaluationTests(unittest.TestCase):
    def setUp(self):
        fixture = planner_tests.ExperimentPlannerTests(
            "test_complete_plan_has_valid_pipelines_and_exact_settings"
        )
        fixture.setUp()
        self.X = fixture.X.copy(deep=True)
        self.y = fixture.y.copy(deep=True)
        self.assessment = deepcopy(fixture.assessment)
        self.research = deepcopy(fixture.research)
        self.reference = deepcopy(fixture.reference)
        self.plan = fixture.plan()
        self.diagnostics = {
            "metrics": {"accuracy": 0.75, "f1_macro": 0.70},
            "converged": True,
            "warnings": [],
        }

    def run_evaluation(self, **options):
        arguments = {
            "random_seeds": [17, 23, 42],
            "max_evaluations": 18,
        }
        arguments.update(options)
        return evaluate_repeated_comparisons(
            self.plan, self.research, self.assessment,
            self.reference, self.X, self.y, **arguments
        )

    def worker(self, **options):
        return patch(
            "backend.agents.comparison_execution.evaluate_with_diagnostics",
            **options,
        )

    def test_complete_runs_have_exact_counts_and_ties(self):
        with self.worker(return_value=self.diagnostics) as worker:
            result = self.run_evaluation()
        self.assertEqual(worker.call_count, 18)
        self.assertEqual(result["attempted_evaluations"], 18)
        self.assertEqual(result["completed_evaluations"], 18)
        self.assertEqual(result["failed_evaluations"], 0)
        for summary in result["summaries"]:
            self.assertEqual(summary["converged_pairs"], 3)
            self.assertEqual(summary["ties"], 3)
            self.assertEqual(summary["mean_f1_macro_delta"], 0)
            self.assertEqual(summary["sample_std_f1_macro_delta"], 0)
        self.assertFalse(result["promotion_allowed"])

    def test_paired_summary_mean_and_sample_standard_deviation(self):
        diagnostics = []
        for candidate_score in (0.6, 0.7, 0.8):
            for _ in range(3):
                for score in (0.5, candidate_score):
                    item = deepcopy(self.diagnostics)
                    item["metrics"]["f1_macro"] = score
                    diagnostics.append(item)
        with self.worker(side_effect=diagnostics):
            result = self.run_evaluation()
        for summary in result["summaries"]:
            self.assertAlmostEqual(summary["mean_f1_macro_delta"], 0.2)
            self.assertAlmostEqual(summary["sample_std_f1_macro_delta"], 0.1)
            self.assertAlmostEqual(summary["baseline_mean_f1_macro"], 0.5)
            self.assertAlmostEqual(summary["candidate_mean_f1_macro"], 0.7)
            self.assertEqual(summary["candidate_wins"], 3)

    def test_split_seeds_change_without_changing_pipeline_parameters(self):
        with self.worker(return_value=self.diagnostics) as worker:
            self.run_evaluation()
        for index, call in enumerate(worker.call_args_list):
            self.assertEqual(
                call.kwargs["random_seed"], [17, 23, 42][index // 6]
            )
            pair = self.plan["comparisons"][(index % 6) // 2]
            role = ("baseline", "candidate")[index % 2]
            self.assertEqual(call.args[0], pair[role])
            self.assertEqual(
                call.kwargs["validation_fraction"],
                self.plan["settings"]["validation_fraction"],
            )
            self.assertEqual(
                call.kwargs["timeout_seconds"], self.plan["timeout_seconds"]
            )

    def test_budget_rejects_whole_request_before_any_worker(self):
        with self.worker(return_value=self.diagnostics) as worker:
            with self.assertRaisesRegex(ValueError, "budget"):
                self.run_evaluation(max_evaluations=17)
        worker.assert_not_called()

    def test_invalid_seed_lists_start_no_worker(self):
        invalid = (
            None, (), [], [17], [17, 17], [True, 23],
            [-1, 23], [17, 4294967296], [17, 1.5],
            list(range(11)),
        )
        with self.worker(return_value=self.diagnostics) as worker:
            for seeds in invalid:
                with self.subTest(seeds=seeds):
                    with self.assertRaises(ValueError):
                        self.run_evaluation(random_seeds=seeds)
        worker.assert_not_called()

    def test_invalid_budgets_start_no_worker(self):
        with self.worker(return_value=self.diagnostics) as worker:
            for budget in (True, 0, -1, 61, 18.0, None):
                with self.subTest(budget=budget):
                    with self.assertRaises(ValueError):
                        self.run_evaluation(max_evaluations=budget)
        worker.assert_not_called()

    def test_changed_live_data_starts_no_worker(self):
        self.X.iloc[0, 0] = 999
        with self.worker(return_value=self.diagnostics) as worker:
            with self.assertRaises(ValueError):
                self.run_evaluation()
        worker.assert_not_called()

    def test_tampered_plan_starts_no_worker(self):
        self.plan["comparisons"][0]["candidate"]["model"][
            "hyperparameters"
        ]["C"] = 123
        with self.worker(return_value=self.diagnostics) as worker:
            with self.assertRaises(ValueError):
                self.run_evaluation()
        worker.assert_not_called()

    def test_nonconverged_pairs_keep_metrics_but_leave_summary(self):
        item = deepcopy(self.diagnostics)
        item["converged"] = False
        item["warnings"] = [{
            "category": "ConvergenceWarning",
            "message": "Iteration limit reached.",
        }]
        with self.worker(
            side_effect=[item] + [self.diagnostics] * 17
        ):
            result = self.run_evaluation()
        first = result["runs"][0]["comparisons"][0]
        self.assertEqual(first["status"], "not_converged")
        self.assertEqual(first["f1_macro_delta"], 0)
        self.assertEqual(first["baseline"]["warnings"], item["warnings"])
        summary = result["summaries"][0]
        self.assertEqual(summary["converged_pairs"], 2)
        self.assertEqual(summary["nonconverged_pairs"], 1)
        self.assertEqual(result["completed_evaluations"], 18)

    def test_timeout_records_missing_pair_and_continues_without_retry(self):
        with self.worker(
            side_effect=[TimeoutError("timed out")] + [self.diagnostics] * 17
        ) as worker:
            result = self.run_evaluation()
        self.assertEqual(worker.call_count, 18)
        self.assertEqual(result["failed_evaluations"], 1)
        first = result["runs"][0]["comparisons"][0]
        self.assertIsNone(first["f1_macro_delta"])
        self.assertIsNone(first["baseline"]["metrics"])
        self.assertEqual(
            first["baseline"]["error"]["code"], "TIMEOUT_EXCEEDED"
        )
        self.assertEqual(result["summaries"][0]["incomplete_pairs"], 1)
        self.assertEqual(result["summaries"][0]["converged_pairs"], 2)

    def test_all_failed_pairs_have_null_summary_statistics(self):
        with self.worker(side_effect=RuntimeError("unavailable")):
            result = self.run_evaluation()
        self.assertEqual(result["failed_evaluations"], 18)
        for summary in result["summaries"]:
            self.assertEqual(summary["incomplete_pairs"], 3)
            self.assertEqual(summary["converged_pairs"], 0)
            self.assertIsNone(summary["mean_f1_macro_delta"])
            self.assertIsNone(summary["sample_std_f1_macro_delta"])
            self.assertIsNone(summary["baseline_mean_f1_macro"])

    def test_inputs_worker_diagnostics_and_returned_plan_are_independent(self):
        original = deepcopy((
            self.plan, self.research, self.assessment, self.reference
        ))
        with self.worker(return_value=self.diagnostics):
            result = self.run_evaluation()
        result["plan"]["comparisons"].clear()
        result["runs"][0]["comparisons"][0]["baseline"]["warnings"].append(
            {"category": "Example", "message": "changed"}
        )
        self.assertEqual(
            (self.plan, self.research, self.assessment, self.reference), original
        )
        self.assertEqual(self.diagnostics["warnings"], [])
        self.assertEqual(
            result["runs"][1]["comparisons"][0]["baseline"]["warnings"], []
        )
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)


if __name__ == "__main__":
    unittest.main()
