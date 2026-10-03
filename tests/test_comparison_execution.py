import json
import unittest
from copy import deepcopy
from unittest.mock import patch

import pandas as pd

from backend.agents.comparison_execution import execute_comparison_plan
from backend.ml.fingerprints import fingerprint_classification_data
import test_experiment_planner as planner_tests


WORKER = "backend.agents.comparison_execution.evaluate_with_diagnostics"


class ComparisonExecutionTests(unittest.TestCase):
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

    def execute(self, **overrides):
        inputs = {
            "plan": self.plan,
            "research": self.research,
            "assessment": self.assessment,
            "reference_pipeline": self.reference,
            "X": self.X,
            "y": self.y,
        }
        inputs.update(overrides)
        return execute_comparison_plan(**inputs)

    def test_complete_execution_reports_measured_deltas_and_counts(self):
        candidate = deepcopy(self.diagnostics)
        candidate["metrics"]["f1_macro"] = 0.80
        with patch(
            WORKER,
            side_effect=[
                deepcopy(value)
                for value in [self.diagnostics, candidate] * 3
            ],
        ) as worker:
            result = self.execute()

        self.assertEqual(worker.call_count, 6)
        self.assertEqual(result["attempted_evaluations"], 6)
        self.assertEqual(result["completed_evaluations"], 6)
        self.assertEqual(result["failed_evaluations"], 0)
        for comparison in result["comparisons"]:
            self.assertEqual(comparison["status"], "completed")
            self.assertAlmostEqual(comparison["f1_macro_delta"], 0.10)
        self.assertEqual(
            result["development_fingerprint"],
            fingerprint_classification_data(self.X, self.y),
        )

    def test_every_worker_receives_the_planned_controls(self):
        with patch(WORKER, return_value=self.diagnostics) as worker:
            self.execute()
        for call in worker.call_args_list:
            settings = self.plan["settings"]
            self.assertEqual(call.kwargs["numeric_columns"], ["value"])
            self.assertEqual(call.kwargs["categorical_columns"], [])
            self.assertEqual(
                call.kwargs["validation_fraction"],
                settings["validation_fraction"],
            )
            self.assertEqual(call.kwargs["random_seed"], settings["random_seed"])
            self.assertEqual(
                call.kwargs["timeout_seconds"], self.plan["timeout_seconds"]
            )
            pd.testing.assert_frame_equal(call.args[1], self.X)
            pd.testing.assert_series_equal(call.args[2], self.y)

    def test_altered_plan_starts_no_worker(self):
        changed = deepcopy(self.plan)
        changed["settings"]["random_seed"] = 42
        with patch(WORKER) as worker:
            with self.assertRaises(ValueError):
                self.execute(plan=changed)
        worker.assert_not_called()

    def test_changed_live_measurements_start_no_worker(self):
        changed = self.X.copy()
        changed.loc[0, "value"] = 999
        with patch(WORKER) as worker:
            with self.assertRaisesRegex(ValueError, "Live development assessment"):
                self.execute(X=changed)
        worker.assert_not_called()

    def test_invalid_input_types_start_no_worker(self):
        with patch(WORKER) as worker:
            for overrides in [{"X": []}, {"y": []}]:
                with self.assertRaises(ValueError):
                    self.execute(**overrides)
        worker.assert_not_called()

    def test_timeout_is_recorded_without_retry_and_other_pairs_continue(self):
        with patch(
            WORKER,
            side_effect=[
                TimeoutError("Timed out"),
                *[deepcopy(self.diagnostics) for _ in range(5)],
            ],
        ) as worker:
            result = self.execute()

        self.assertEqual(worker.call_count, 6)
        self.assertEqual(result["failed_evaluations"], 1)
        first = result["comparisons"][0]
        self.assertEqual(first["status"], "incomplete")
        self.assertIsNone(first["f1_macro_delta"])
        self.assertEqual(
            first["baseline"]["error"]["code"], "TIMEOUT_EXCEEDED"
        )
        self.assertEqual(result["comparisons"][1]["status"], "completed")

    def test_execution_failure_records_no_fabricated_metrics(self):
        with patch(WORKER, side_effect=RuntimeError("Worker failed")):
            result = self.execute()
        self.assertEqual(result["completed_evaluations"], 0)
        self.assertEqual(result["failed_evaluations"], 6)
        for comparison in result["comparisons"]:
            self.assertIsNone(comparison["f1_macro_delta"])
            for role in ("baseline", "candidate"):
                evaluation = comparison[role]
                self.assertIsNone(evaluation["metrics"])
                self.assertIsNone(evaluation["converged"])
                self.assertEqual(
                    evaluation["error"]["code"], "EXECUTION_FAILED"
                )

    def test_nonconverged_fit_preserves_metrics_and_warnings(self):
        diagnostics = deepcopy(self.diagnostics)
        diagnostics["converged"] = False
        diagnostics["warnings"] = [{"category": "ConvergenceWarning", "message": "Maximum iterations reached."}]
        with patch(WORKER, return_value=diagnostics):
            result = self.execute()
        self.assertEqual(result["completed_evaluations"], 6)
        self.assertEqual(result["failed_evaluations"], 0)
        for comparison in result["comparisons"]:
            self.assertEqual(comparison["status"], "not_converged")
            self.assertEqual(comparison["f1_macro_delta"], 0)
            self.assertEqual(
                comparison["baseline"]["warnings"],
                [{"category": "ConvergenceWarning", "message": "Maximum iterations reached."}],
            )

    def test_malformed_diagnostics_are_recorded_as_failures(self):
        invalid = [
            None,
            {"metrics": {}},
            {
                "metrics": {"accuracy": 0.8, "f1_macro": float("nan")},
                "converged": True, "warnings": [],
            },
            {
                "metrics": {"accuracy": True, "f1_macro": 0.8},
                "converged": True, "warnings": [],
            },
            {
                "metrics": {"accuracy": 0.8, "f1_macro": 1.1},
                "converged": True, "warnings": [],
            },
            {
                "metrics": {"accuracy": 0.8, "f1_macro": 0.8},
                "converged": "yes", "warnings": [],
            },
            {
                "metrics": {"accuracy": 0.8, "f1_macro": 0.8},
                "converged": True, "warnings": [123],
            },
        ]
        for diagnostics in invalid:
            with self.subTest(diagnostics=diagnostics):
                with patch(WORKER, return_value=diagnostics):
                    result = self.execute()
                self.assertEqual(result["failed_evaluations"], 6)
                self.assertEqual(
                    result["comparisons"][0]["baseline"]["error"]["code"],
                    "INVALID_DIAGNOSTICS",
                )

    def test_worker_mutations_do_not_change_inputs_or_later_evaluations(self):
        original = deepcopy((
            self.plan, self.research, self.assessment, self.reference
        ))
        original_X = self.X.copy(deep=True)
        original_y = self.y.copy(deep=True)

        def mutating_worker(specification, X, y, **settings):
            pd.testing.assert_frame_equal(X, original_X)
            pd.testing.assert_series_equal(y, original_y)
            specification["model"]["hyperparameters"]["C"] = 999
            X.iloc[0, 0] = 999
            y.iloc[0] = 999
            settings["numeric_columns"].clear()
            return deepcopy(self.diagnostics)

        with patch(WORKER, side_effect=mutating_worker):
            self.execute()

        self.assertEqual(
            (self.plan, self.research, self.assessment, self.reference),
            original,
        )
        pd.testing.assert_frame_equal(self.X, original_X)
        pd.testing.assert_series_equal(self.y, original_y)

    def test_results_do_not_share_worker_diagnostics(self):
        with patch(WORKER, return_value=self.diagnostics):
            result = self.execute()
        first = result["comparisons"][0]
        first["baseline"]["metrics"]["f1_macro"] = 0
        first["baseline"]["warnings"].append("Changed")
        self.assertEqual(self.diagnostics["metrics"]["f1_macro"], 0.70)
        self.assertEqual(self.diagnostics["warnings"], [])
        self.assertEqual(first["candidate"]["metrics"]["f1_macro"], 0.70)
        self.assertEqual(first["candidate"]["warnings"], [])

    def test_result_is_finite_json_with_nonnegative_durations(self):
        with patch(WORKER, return_value=self.diagnostics):
            result = self.execute()
        self.assertEqual(
            json.loads(json.dumps(result, allow_nan=False)), result
        )
        self.assertGreaterEqual(result["duration_seconds"], 0)
        for comparison in result["comparisons"]:
            for role in ("baseline", "candidate"):
                self.assertGreaterEqual(
                    comparison[role]["duration_seconds"], 0
                )


if __name__ == "__main__":
    unittest.main()
