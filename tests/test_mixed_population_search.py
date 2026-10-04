from copy import deepcopy
import unittest
from unittest.mock import Mock, patch

import test_random_search as random_tests
from jsonschema import Draft202012Validator

from backend.ai.benchmark_client import GridBoundedBenchmarkClient
from backend.evolution import search
from backend.evolution.search_space import classification_search_space


class MixedPopulationSearchTests(unittest.TestCase):
    def setUp(self):
        self.fixture = random_tests.RandomSearchTests(
            "test_exact_budget_and_controls_reach_workers"
        )
        self.fixture.setUp()
        self.space = classification_search_space(self.fixture.reference)
        self.parents = deepcopy(self.space["reference_pipelines"])

    def evaluate(self, pipelines, *args, **kwargs):
        return {
            "ranked": [
                {
                    "pipeline": deepcopy(item),
                    "metrics": {"accuracy": 0.75, "f1_macro": 0.7},
                    "converged": True, "warnings": [],
                }
                for item in pipelines
            ],
            "failures": [],
            "attempted_evaluations": len(pipelines),
        }

    def run_search(self, **options):
        controls = {
            "offspring_per_parent": 2,
            "survivor_count": 2,
            "max_generations": 3,
            "numeric_columns": ["value"],
            "categorical_columns": [],
            "validation_fraction": 0.5,
            "random_seed": 17,
            "timeout_seconds": 30,
            "max_evaluations": 8,
            "search_space": self.space,
        }
        controls.update(options)
        return search.run_population_search(
            self.parents, self.fixture.X, self.fixture.y, **controls,
        )

    def test_two_fit_cap_evaluates_both_starting_references(self):
        with patch.object(
            search, "evaluate_population", side_effect=self.evaluate,
        ) as worker:
            result = self.run_search(max_evaluations=2)
        self.assertEqual(result["total_evaluations"], 2)
        self.assertEqual(worker.call_args.args[0], self.parents)
        self.assertEqual(result["stop_reason"], "max_evaluations")
        self.assertEqual(result["search_space"]["candidate_count"], 668)

    def test_guided_search_uses_only_shared_grid_and_respects_call_cap(self):
        import json

        provider = Mock()
        def propose(prompt, *, schema, **options):
            validator = Draft202012Validator(schema)
            candidate = next(
                item for item in reversed(self.space["candidates"])
                if validator.is_valid(item)
            )
            return json.dumps(candidate)
        provider.generate.side_effect = propose
        client = GridBoundedBenchmarkClient(
            provider, self.fixture.reference,
            search_space=self.space, max_calls=2,
        )
        original = deepcopy(self.space)
        with patch.object(
            search, "evaluate_population", side_effect=self.evaluate,
        ):
            result = self.run_search(llm_client=client)
        self.assertEqual(client.model_calls, 2)
        self.assertEqual(provider.generate.call_count, 2)
        self.assertEqual(result["total_evaluations"], 8)
        self.assertEqual(self.space, original)
        for generation in result["history"]:
            for candidate in generation["candidate_pipelines"]:
                self.assertIn(candidate, self.space["candidates"])
            for attempt in generation["llm_attempts"]:
                self.assertNotEqual(
                    attempt.get("error_type"), "LLMCallBudgetExceeded",
                )

    def test_outside_proposal_is_rejected_before_evaluation(self):
        import json

        provider = Mock()
        candidate = deepcopy(self.fixture.reference)
        candidate["model"]["hyperparameters"]["max_iter"] = 6000
        provider.generate.return_value = json.dumps(candidate)
        with patch.object(
            search, "evaluate_population", side_effect=self.evaluate,
        ):
            result = self.run_search(
                llm_client=provider, max_generations=1,
            )
        attempts = result["history"][0]["llm_attempts"]
        self.assertEqual(len(attempts), 2)
        self.assertTrue(all(item["status"] == "failed" for item in attempts))
        self.assertNotIn(
            candidate, result["history"][0]["candidate_pipelines"],
        )

    def test_changed_starting_parents_start_no_evaluation_or_proposal(self):
        provider = Mock()
        self.parents = self.parents[:1]
        with patch.object(search, "evaluate_population") as worker:
            with self.assertRaisesRegex(ValueError, "Initial parents"):
                self.run_search(llm_client=provider)
        worker.assert_not_called()
        provider.generate.assert_not_called()


if __name__ == "__main__":
    unittest.main()
