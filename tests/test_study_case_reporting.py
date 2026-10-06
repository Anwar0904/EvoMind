from copy import deepcopy
import json
from pathlib import Path
import unittest

from backend.evaluation.study_reporting import build_study_case_report
from backend.evolution.lineage import pipeline_id

ROOT = Path(__file__).resolve().parents[1]


class StudyCaseReportingTests(unittest.TestCase):
    def setUp(self):
        self.parent = json.loads(
            (ROOT / "contracts/examples/pipeline.v1.json").read_text(
                encoding="utf-8"
            )
        )
        self.parent["model"]["hyperparameters"]["C"] = 1.0
        self.child = deepcopy(self.parent)
        self.child["model"]["hyperparameters"]["C"] = 10.0

    def measured(self, pipeline, score, converged=True):
        return {
            "pipeline": deepcopy(pipeline),
            "metrics": {"accuracy": score, "f1_macro": score},
            "converged": converged,
            "warnings": [],
        }

    def event(self, operator, parent, child):
        return {
            "operator": operator, "status": "included",
            "parent_ids": [pipeline_id(parent)],
            "parent_indices": [0], "child_id": pipeline_id(child),
        }

    def fixture(self):
        guided = {
            "best_pipeline": deepcopy(self.child),
            "total_evaluations": 2,
            "history": [{
                "generation": 1,
                "parents": [deepcopy(self.parent)],
                "candidate_pipelines": [
                    deepcopy(self.parent), deepcopy(self.child)
                ],
                "llm_attempts": [{
                    "parent_index": 0, "status": "proposed",
                    "pipeline": deepcopy(self.child),
                }],
                "lineage": [
                    self.event("retained", self.parent, self.parent),
                    self.event("llm", self.parent, self.child),
                ],
                "population": {
                    "ranked": [
                        self.measured(self.child, 0.8),
                        self.measured(self.parent, 0.7),
                    ],
                    "failures": [],
                },
                "new_evaluations": 2, "total_evaluations": 2,
            }],
        }
        return {
            "dataset": "iris", "joint_seed": 101,
            "strategies": {
                "random": {"total_evaluations": 2},
                "mutation_only": {"total_evaluations": 2},
                "llm_guided": guided,
            },
            "best_f1_macro": {
                "random": 0.7, "mutation_only": 0.75, "llm_guided": 0.8,
            },
            "llm": {
                "actual_model_calls": 1,
                "calls": [{
                    "model_called": True,
                    "status": "valid_grid_proposal",
                    "duration_seconds": 2.5,
                    "provider_response_metadata": {
                        "token_usage": {"prompt_eval_count": 100, "eval_count": 20}
                    },
                }],
            },
        }

    def test_direct_winner_scores_resources_and_metadata(self):
        report = build_study_case_report(self.fixture())
        self.assertEqual(report["actual_fits"], 6)
        self.assertEqual(report["actual_provider_calls"], 1)
        self.assertEqual(report["recorded_provider_seconds"], 2.5)
        self.assertAlmostEqual(
            report["comparisons"][0]["llm_minus_baseline"], 0.05
        )
        self.assertEqual(report["proposal_counts"]["admitted_completed"], 1)
        self.assertEqual(
            report["attribution"]["winner"]["origin"]["operator"], "llm"
        )
        self.assertEqual(
            report["provider_response_metadata"][0]["token_usage"]["eval_count"],
            20,
        )

    def test_missing_baseline_is_excluded_without_zero_imputation(self):
        case = self.fixture()
        case["best_f1_macro"]["mutation_only"] = None
        report = build_study_case_report(case)
        comparison = report["comparisons"][0]
        self.assertFalse(comparison["usable"])
        self.assertIsNone(comparison["llm_minus_baseline"])
        self.assertEqual(comparison["missing_strategies"], ["mutation_only"])
        self.assertTrue(report["comparisons"][1]["usable"])

    def test_rejection_and_unavailable_metadata_are_preserved(self):
        case = self.fixture()
        case["llm"]["calls"].append({
            "model_called": True, "status": "failed_or_rejected",
            "duration_seconds": 3.0,
            "rejection_reason": "request_schema_violation",
        })
        case["llm"]["actual_model_calls"] = 2
        report = build_study_case_report(case)
        self.assertEqual(report["actual_provider_calls"], 2)
        self.assertEqual(report["recorded_provider_seconds"], 5.5)
        self.assertEqual(
            report["rejection_reason_counts"], {"request_schema_violation": 1}
        )
        self.assertIsNone(report["provider_response_metadata"][1])

    def test_non_called_records_do_not_inflate_provider_usage(self):
        case = self.fixture()
        case["llm"]["calls"].append({
            "model_called": False, "status": "call_cap_reached",
        })
        report = build_study_case_report(case)
        self.assertEqual(report["actual_provider_calls"], 1)
        self.assertEqual(report["recorded_provider_seconds"], 2.5)

    def test_nonconverged_proposal_is_counted_separately(self):
        case = self.fixture()
        guided = case["strategies"]["llm_guided"]
        guided["history"][0]["population"]["ranked"][0]["converged"] = False
        guided["best_pipeline"] = deepcopy(self.parent)
        case["best_f1_macro"]["llm_guided"] = 0.7
        report = build_study_case_report(case)
        self.assertEqual(
            report["proposal_counts"]["admitted_completed_nonconverged"], 1
        )
        self.assertEqual(
            report["attribution"]["winner"]["origin"]["operator"],
            "initial_parent",
        )

    def test_changed_counts_scores_and_invalid_values_are_rejected(self):
        mutations = [
            lambda c: c["llm"].update(actual_model_calls=2),
            lambda c: c["best_f1_macro"].update(llm_guided=0.9),
            lambda c: c["best_f1_macro"].update(random=True),
            lambda c: c["best_f1_macro"].update(random=float("nan")),
            lambda c: c["strategies"]["random"].update(total_evaluations=True),
            lambda c: c["llm"]["calls"][0].update(duration_seconds=-1),
            lambda c: c.update(joint_seed=True),
        ]
        for mutation in mutations:
            with self.subTest(mutation=mutation):
                case = self.fixture()
                mutation(case)
                with self.assertRaises(ValueError):
                    build_study_case_report(case)

    def test_invalid_lineage_is_not_reported_as_valid_attribution(self):
        case = self.fixture()
        case["strategies"]["llm_guided"]["history"][0]["lineage"] = []
        with self.assertRaises(ValueError):
            build_study_case_report(case)

    def test_source_and_report_snapshots_are_independent(self):
        case = self.fixture()
        original = deepcopy(case)
        first = build_study_case_report(case)
        second = build_study_case_report(case)
        self.assertEqual(first, second)
        self.assertEqual(case, original)
        first["scores"]["random"] = 0
        first["provider_response_metadata"][0]["token_usage"]["eval_count"] = 999
        self.assertEqual(case, original)
        self.assertEqual(second["scores"]["random"], 0.7)


if __name__ == "__main__":
    unittest.main()
