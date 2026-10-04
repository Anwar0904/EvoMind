from copy import deepcopy
import json
from pathlib import Path
import unittest

from backend.evolution.lineage import pipeline_id
from backend.evolution.llm_attribution import build_llm_attribution

ROOT = Path(__file__).resolve().parents[1]


class LLMAttributionTests(unittest.TestCase):
    def setUp(self):
        self.reference = json.loads(
            (ROOT / "contracts/examples/pipeline.v1.json").read_text(
                encoding="utf-8"
            )
        )
        self.reference["model"]["hyperparameters"]["C"] = 1.0
        self.proposal = self.pipeline(10.0)
        self.descendant = self.pipeline(100.0)
        self.independent = self.pipeline(0.1)

    def pipeline(self, strength):
        result = deepcopy(self.reference)
        result["model"]["hyperparameters"]["C"] = strength
        return result

    def measured(self, pipeline, score, converged=True):
        return {
            "pipeline": deepcopy(pipeline),
            "metrics": {"accuracy": score, "f1_macro": score},
            "converged": converged, "warnings": [],
        }

    def event(self, operator, parent, child, index=0, status="included"):
        return {
            "operator": operator, "status": status,
            "parent_ids": [pipeline_id(parent)],
            "parent_indices": [index], "child_id": pipeline_id(child),
        }

    def fixture(self):
        return {
            "best_pipeline": deepcopy(self.proposal),
            "total_evaluations": 2,
            "history": [{
                "generation": 1,
                "parents": [deepcopy(self.reference)],
                "candidate_pipelines": [
                    deepcopy(self.reference), deepcopy(self.proposal)
                ],
                "llm_attempts": [{
                    "parent_index": 0, "status": "proposed",
                    "pipeline": deepcopy(self.proposal),
                }],
                "lineage": [
                    self.event("retained", self.reference, self.reference),
                    self.event("llm", self.reference, self.proposal),
                ],
                "population": {
                    "ranked": [
                        self.measured(self.proposal, 0.8),
                        self.measured(self.reference, 0.7),
                    ],
                    "failures": [],
                },
                "new_evaluations": 2, "total_evaluations": 2,
            }],
        }

    def second_generation(self):
        result = self.fixture()
        result["history"].append({
            "generation": 2,
            "parents": [deepcopy(self.proposal), deepcopy(self.reference)],
            "candidate_pipelines": [
                deepcopy(self.proposal), deepcopy(self.reference),
                deepcopy(self.descendant), deepcopy(self.independent),
            ],
            "llm_attempts": [],
            "lineage": [
                self.event("retained", self.proposal, self.proposal),
                self.event("retained", self.reference, self.reference, 1),
                self.event("mutation", self.proposal, self.descendant),
                self.event("mutation", self.reference, self.independent, 1),
            ],
            "population": {
                "ranked": [
                    self.measured(self.independent, 0.95),
                    self.measured(self.descendant, 0.9),
                    self.measured(self.proposal, 0.8),
                    self.measured(self.reference, 0.7),
                ],
                "failures": [],
            },
            "new_evaluations": 2, "total_evaluations": 4,
        })
        result["total_evaluations"] = 4
        result["best_pipeline"] = deepcopy(self.independent)
        return result

    def test_direct_proposal_is_admitted_and_evaluated(self):
        report = build_llm_attribution(self.fixture())
        proposal = report["proposals"][0]
        self.assertTrue(proposal["admitted"])
        self.assertEqual(proposal["evaluation_status"], "completed")
        self.assertEqual(proposal["first_evaluated_generation"], 1)
        self.assertEqual(proposal["metrics"]["f1_macro"], 0.8)
        self.assertEqual(report["winner"]["origin"]["operator"], "llm")
        self.assertEqual(report["winner"]["llm_ancestor_proposal_ids"],
                         [pipeline_id(self.proposal)])

    def test_independent_mutation_winner_has_no_llm_ancestry(self):
        report = build_llm_attribution(self.second_generation())
        self.assertEqual(report["recorded_unique_evaluations"], 4)
        self.assertEqual(report["winner"]["origin"]["operator"], "mutation")
        self.assertEqual(report["winner"]["llm_ancestor_proposal_ids"], [])
        self.assertEqual(report["proposals"][0]["evaluated_descendant_ids"],
                         [pipeline_id(self.descendant)])

    def test_mutated_proposal_descendant_retains_ancestry(self):
        source = self.second_generation()
        source["best_pipeline"] = deepcopy(self.descendant)
        report = build_llm_attribution(source)
        self.assertEqual(report["winner"]["origin"]["operator"], "mutation")
        self.assertEqual(report["winner"]["llm_ancestor_proposal_ids"],
                         [pipeline_id(self.proposal)])

    def test_cached_duplicate_is_not_admitted_or_counted_as_new_fit(self):
        source = self.second_generation()
        source["history"][1]["llm_attempts"] = [{
            "parent_index": 0, "status": "skipped_duplicate",
            "pipeline": deepcopy(self.proposal),
        }]
        report = build_llm_attribution(source)
        duplicate = report["proposals"][1]
        self.assertFalse(duplicate["admitted"])
        self.assertTrue(duplicate["evaluation_predates_proposal"])
        self.assertEqual(duplicate["first_evaluated_generation"], 1)
        self.assertEqual(report["recorded_unique_evaluations"], 4)

    def test_admitted_but_unevaluated_proposal_has_no_fabricated_metrics(self):
        source = self.fixture()
        entry = source["history"][0]
        entry["population"]["ranked"] = [self.measured(self.reference, 0.7)]
        entry["new_evaluations"] = entry["total_evaluations"] = 1
        source["total_evaluations"] = 1
        source["best_pipeline"] = deepcopy(self.reference)
        report = build_llm_attribution(source)
        proposal = report["proposals"][0]
        self.assertTrue(proposal["admitted"])
        self.assertEqual(proposal["evaluation_status"], "not_recorded")
        self.assertIsNone(proposal["metrics"])
        self.assertIsNone(proposal["first_evaluated_generation"])

    def test_failed_fit_and_nonconvergence_remain_distinct(self):
        source = self.fixture()
        population = source["history"][0]["population"]
        population["ranked"] = [self.measured(self.reference, 0.7)]
        population["failures"] = [{
            "pipeline": deepcopy(self.proposal), "error": "Timed out",
        }]
        source["best_pipeline"] = deepcopy(self.reference)
        report = build_llm_attribution(source)
        self.assertEqual(report["proposals"][0]["evaluation_status"], "failed")
        self.assertIsNone(report["proposals"][0]["metrics"])

        source = self.fixture()
        source["history"][0]["population"]["ranked"][0]["converged"] = False
        source["best_pipeline"] = deepcopy(self.reference)
        report = build_llm_attribution(source)
        self.assertEqual(report["proposals"][0]["evaluation_status"], "completed")
        self.assertFalse(report["proposals"][0]["converged"])

    def test_failed_provider_attempt_has_no_candidate_identity(self):
        source = self.fixture()
        source["history"][0]["llm_attempts"].append({
            "parent_index": 0, "status": "failed", "error_type": "TimeoutError",
        })
        attempt = build_llm_attribution(source)["proposals"][1]
        self.assertFalse(attempt["admitted"])
        self.assertIsNone(attempt["pipeline_id"])
        self.assertEqual(attempt["evaluation_status"], "not_recorded")

    def test_terminal_evaluations_outside_history_are_explicit(self):
        source = self.fixture()
        source["total_evaluations"] = 3
        report = build_llm_attribution(source)
        self.assertEqual(report["evaluations_outside_completed_history"], 1)
        self.assertEqual(report["recorded_unique_evaluations"], 2)

    def test_wrong_counts_and_changed_cached_metrics_are_rejected(self):
        source = self.fixture()
        source["history"][0]["new_evaluations"] = 1
        with self.assertRaises(ValueError):
            build_llm_attribution(source)
        source = self.second_generation()
        source["history"][1]["population"]["ranked"][2]["metrics"]["f1_macro"] = 0.6
        with self.assertRaises(ValueError):
            build_llm_attribution(source)

    def test_invalid_parent_identity_and_false_inclusion_are_rejected(self):
        source = self.fixture()
        source["history"][0]["lineage"][1]["parent_ids"] = ["changed"]
        with self.assertRaises(ValueError):
            build_llm_attribution(source)
        source = self.fixture()
        source["history"][0]["llm_attempts"][0]["status"] = "skipped_duplicate"
        with self.assertRaises(ValueError):
            build_llm_attribution(source)

    def test_incomplete_history_and_nonfinite_scores_are_rejected(self):
        for generation in (2, True):
            source = self.fixture()
            source["history"][0]["generation"] = generation
            with self.assertRaises(ValueError):
                build_llm_attribution(source)
        source = self.fixture()
        source["history"][0]["population"]["ranked"][0]["metrics"]["f1_macro"] = float("nan")
        with self.assertRaises(ValueError):
            build_llm_attribution(source)

    def test_source_and_future_reports_are_independent(self):
        source = self.fixture()
        original = deepcopy(source)
        first = build_llm_attribution(source)
        first["proposals"][0]["metrics"]["f1_macro"] = 0.0
        second = build_llm_attribution(source)
        self.assertEqual(source, original)
        self.assertEqual(second["proposals"][0]["metrics"]["f1_macro"], 0.8)
        self.assertEqual(json.loads(json.dumps(second, allow_nan=False)), second)


if __name__ == "__main__":
    unittest.main()
