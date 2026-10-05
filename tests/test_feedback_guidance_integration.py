from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import pandas as pd

from backend.evolution.lineage import (
    build_lineage_event, pipeline_id, validate_generation_lineage,
)
from backend.evolution.search import run_population_search

ROOT = Path(__file__).resolve().parents[1]


class FeedbackGuidanceIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.reference = json.loads(
            (ROOT / "contracts/examples/pipeline.v1.json").read_text(
                encoding="utf-8"
            )
        )
        self.reference["model"]["hyperparameters"]["C"] = 1.0
        self.reference["model"]["hyperparameters"]["max_iter"] = 5000
        self.X = pd.DataFrame({"amount": [float(i) for i in range(24)]})
        self.y = pd.Series([i % 2 for i in range(24)], name="target")
        self.evaluated = []
        self.provider_calls = []
        self.proposal = deepcopy(self.reference)
        self.proposal["model"]["hyperparameters"]["C"] = 10.0
        owner = self

        class Provider:
            fail = False

            @property
            def remaining_calls(self):
                return max(0, 1 - len(owner.provider_calls))

            def generate(self, prompt, *, schema=None, timeout_seconds=None):
                if self.remaining_calls == 0:
                    raise AssertionError("Provider-call cap exceeded.")
                owner.provider_calls.append({
                    "prompt": prompt,
                    "evaluations_seen": len(owner.evaluated),
                })
                if self.fail:
                    raise RuntimeError("Synthetic provider failure.")
                return json.dumps(owner.proposal)

        self.client = Provider()

    def population(self, parents, *, lineage, random_seed, **kwargs):
        candidates = []
        for index, parent in enumerate(parents):
            retained = deepcopy(parent)
            candidates.append(retained)
            lineage.append(build_lineage_event(
                operator="retained", parents=[parent], child=retained,
                parent_indices=[index], status="included",
                random_seed=random_seed,
            ))
        for index, parent in enumerate(parents):
            child = deepcopy(parent)
            child["model"]["hyperparameters"]["C"] += 1.0
            candidates.append(child)
            lineage.append(build_lineage_event(
                operator="mutation", parents=[parent], child=child,
                parent_indices=[index], status="included",
                random_seed=random_seed,
            ))
        return candidates

    def evaluate(self, pipelines, X, y, **kwargs):
        ranked = []
        for pipeline in pipelines:
            self.evaluated.append(deepcopy(pipeline))
            score = 0.5 + pipeline["model"]["hyperparameters"]["C"] * 0.01
            ranked.append({
                "pipeline": deepcopy(pipeline),
                "metrics": {"accuracy": score, "f1_macro": score},
                "converged": True,
                "warnings": [],
            })
        ranked.sort(key=lambda entry: entry["metrics"]["f1_macro"], reverse=True)
        return {
            "ranked": ranked, "failures": [],
            "attempted_evaluations": len(pipelines),
        }

    def search(self, **overrides):
        controls = {
            "offspring_per_parent": 1,
            "survivor_count": 1,
            "max_generations": 3,
            "numeric_columns": ["amount"],
            "categorical_columns": [],
            "validation_fraction": 0.2,
            "random_seed": 17,
            "timeout_seconds": 30,
            "max_evaluations": 5,
            "llm_client": self.client,
            "llm_scheduling": "after_measured_feedback",
        }
        controls.update(overrides)
        with patch(
            "backend.evolution.search.build_next_population",
            side_effect=self.population,
        ):
            with patch(
                "backend.evolution.search.evaluate_population",
                side_effect=self.evaluate,
            ):
                return run_population_search(
                    [deepcopy(self.reference)], self.X.copy(), self.y.copy(),
                    **controls,
                )

    def test_measured_feedback_proposal_priority_and_descendant_evaluation(self):
        result = self.search()
        self.assertEqual(result["total_evaluations"], 5)
        self.assertEqual(len(self.provider_calls), 1)
        self.assertEqual(self.provider_calls[0]["evaluations_seen"], 2)
        self.assertIn('"measured_count": 2', self.provider_calls[0]["prompt"])
        self.assertEqual(
            [item["model"]["hyperparameters"]["C"] for item in self.evaluated],
            [1.0, 2.0, 10.0, 3.0, 11.0],
        )
        self.assertEqual(
            result["history"][0]["guidance_schedule"]["reason"],
            "waiting_for_measured_feedback",
        )
        self.assertEqual(
            result["history"][1]["guidance_schedule"]
                ["reserved_descendant_evaluations"],
            1,
        )
        self.assertEqual(
            result["history"][2]["parents"][0], self.proposal,
        )
        self.assertEqual(
            result["best_pipeline"]["model"]["hyperparameters"]["C"], 11.0,
        )
        for generation in result["history"]:
            validate_generation_lineage(generation)
        mutation = next(
            event for event in result["history"][2]["lineage"]
            if event["operator"] == "mutation"
        )
        self.assertEqual(mutation["parent_ids"], [pipeline_id(self.proposal)])
        self.assertEqual(mutation["child_id"], pipeline_id(result["best_pipeline"]))

    def test_two_fit_budget_starts_no_provider_call(self):
        result = self.search(max_evaluations=2)
        self.assertEqual(result["total_evaluations"], 2)
        self.assertEqual(self.provider_calls, [])
        self.assertEqual(result["history"][0]["llm_attempts"], [])

    def test_failed_proposal_releases_descendant_reservation(self):
        self.client.fail = True
        result = self.search()
        self.assertEqual(len(self.provider_calls), 1)
        self.assertEqual(result["history"][1]["llm_attempts"][0]["status"], "failed")
        schedule = result["history"][1]["guidance_schedule"]
        self.assertEqual(schedule["reserved_descendant_evaluations"], 0)
        self.assertEqual(schedule["evaluation_cap"], 3)
        self.assertLessEqual(result["total_evaluations"], 5)
        self.assertNotIn(self.proposal, self.evaluated)

    def test_last_generation_can_evaluate_a_direct_proposal(self):
        result = self.search(max_generations=2, max_evaluations=3)
        self.assertEqual(result["total_evaluations"], 3)
        self.assertEqual(result["best_pipeline"], self.proposal)
        self.assertEqual(
            result["history"][1]["guidance_schedule"]
                ["reserved_descendant_evaluations"],
            0,
        )
        self.assertEqual(len(self.provider_calls), 1)

    def test_legacy_policy_preserves_immediate_proposals(self):
        result = self.search(llm_scheduling="legacy")
        self.assertEqual(self.provider_calls[0]["evaluations_seen"], 0)
        self.assertNotIn("llm_scheduling", result)
        for generation in result["history"]:
            self.assertNotIn("guidance_schedule", generation)

    def test_unknown_or_clientless_policy_starts_no_generation(self):
        for overrides in (
            {"llm_scheduling": "unknown"},
            {"llm_scheduling": True},
            {"llm_client": None},
        ):
            with self.subTest(overrides=overrides):
                with patch(
                    "backend.evolution.search.build_next_population"
                ) as population:
                    with self.assertRaises(ValueError):
                        self.search(**overrides)
                population.assert_not_called()
        self.assertEqual(self.provider_calls, [])

    def test_offspring_attempt_limit_is_enforced(self):
        from backend.evolution.llm_offspring import generate_llm_offspring

        result = generate_llm_offspring(
            self.client,
            [deepcopy(self.reference), deepcopy(self.reference)],
            "Improve development macro F1",
            max_attempts=1,
        )
        self.assertEqual(len(self.provider_calls), 1)
        self.assertEqual(len(result["attempts"]), 1)
        self.assertEqual(result["unattempted_count"], 1)


if __name__ == "__main__":
    unittest.main()
