from copy import deepcopy
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

import test_comparison_supervisor as supervisor_tests
from backend.agents.critic import critique_comparison_record
from backend.agents.critic_guided_search import (
    run_critic_guided_population_search,
    select_critic_search_parents,
)
from backend.memory.storage import LocalMemoryStore


GATE = "backend.agents.critic_guided_search.run_assessed_population_search"


class CriticGuidedSearchTests(unittest.TestCase):
    def setUp(self):
        fixture = supervisor_tests.ComparisonSupervisorTests(
            "test_complete_cycle_persists_and_reviews_verified_record"
        )
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.fixture = fixture
        with patch(
            supervisor_tests.WORKER,
            return_value=deepcopy(fixture.diagnostics),
        ):
            output = fixture.run_cycle()
        self.record = deepcopy(output["comparison_record"])
        self.review = deepcopy(output["critic_review"])
        self.X = fixture.X.copy(deep=True)
        self.y = fixture.y.copy(deep=True)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.store = LocalMemoryStore(temporary.name)

    def set_scores(self, baseline, candidate):
        pair = self.record["result"]["comparisons"][0]
        pair["baseline"]["metrics"]["f1_macro"] = baseline
        pair["candidate"]["metrics"]["f1_macro"] = candidate
        pair["f1_macro_delta"] = candidate - baseline
        self.review = critique_comparison_record(self.record)

    def search(self, **changes):
        options = {
            "assessment_store": self.store,
            "offspring_per_parent": 1,
            "survivor_count": 1,
            "max_generations": 2,
            "max_evaluations": 4,
            "timeout_seconds": 5,
            "search_timeout_seconds": 20,
        }
        options.update(changes)
        return run_critic_guided_population_search(
            self.record, self.review, self.X, self.y, **options
        )

    def test_candidate_advantage_selects_candidate(self):
        self.set_scores(0.5, 0.8)
        parents = select_critic_search_parents(self.record, self.review)
        self.assertEqual(
            parents, [self.record["plan"]["comparisons"][0]["candidate"]]
        )

    def test_baseline_advantage_selects_baseline(self):
        self.set_scores(0.8, 0.5)
        parents = select_critic_search_parents(self.record, self.review)
        self.assertEqual(
            parents, [self.record["plan"]["comparisons"][0]["baseline"]]
        )

    def test_no_material_difference_keeps_baseline(self):
        self.assertEqual(
            select_critic_search_parents(self.record, self.review),
            [self.record["plan"]["comparisons"][0]["baseline"]],
        )

    def test_nonconvergence_supplies_no_parent_or_search(self):
        pair = self.record["result"]["comparisons"][0]
        pair["baseline"]["converged"] = False
        pair["baseline"]["warnings"] = [
            {"category": "ConvergenceWarning", "message": "Iteration limit"}
        ]
        pair["status"] = "not_converged"
        self.review = critique_comparison_record(self.record)
        with patch(GATE) as gate:
            with self.assertRaisesRegex(ValueError, "No conclusive"):
                self.search()
        gate.assert_not_called()

    def test_failed_pair_supplies_no_parent(self):
        with patch(
            supervisor_tests.WORKER,
            side_effect=TimeoutError("Timed out"),
        ):
            output = self.fixture.run_cycle()
        with self.assertRaisesRegex(ValueError, "No conclusive"):
            select_critic_search_parents(
                output["comparison_record"], output["critic_review"]
            )

    def test_tampered_review_starts_no_search(self):
        self.review["reviews"][0]["outcome"] = "candidate_better_on_holdout"
        with patch(GATE) as gate:
            with self.assertRaises(ValueError):
                self.search()
        gate.assert_not_called()

    def test_changed_live_data_starts_no_search(self):
        self.X.iloc[0, 0] = 999
        with patch(GATE) as gate:
            with self.assertRaises(ValueError):
                self.search()
        gate.assert_not_called()

    def test_invalid_budgets_start_no_search_or_publication(self):
        for changes in (
            {"offspring_per_parent": True},
            {"offspring_per_parent": 0},
            {"survivor_count": 0},
            {"max_generations": -1},
            {"max_evaluations": 0},
            {"max_memory_records": 0},
            {"timeout_seconds": float("nan")},
            {"search_timeout_seconds": float("inf")},
            {"search_timeout_seconds": False},
        ):
            with self.subTest(changes=changes), patch(GATE) as gate:
                with self.assertRaises(ValueError):
                    self.search(**changes)
                gate.assert_not_called()
        self.assertEqual(list(self.store.root.glob("*.json")), [])

    def test_gate_receives_reviewed_protocol_and_explicit_budgets(self):
        with patch(GATE, return_value={"search_result": {}}) as gate:
            self.search()
        arguments = gate.call_args
        self.assertEqual(
            arguments.args[0],
            [self.record["plan"]["comparisons"][0]["baseline"]],
        )
        settings = self.record["plan"]["settings"]
        self.assertEqual(arguments.kwargs["validation_fraction"], settings["validation_fraction"])
        self.assertEqual(arguments.kwargs["random_seed"], settings["random_seed"])
        self.assertEqual(arguments.kwargs["max_evaluations"], 4)
        self.assertEqual(arguments.kwargs["search_timeout_seconds"], 20)
        self.assertEqual(
            arguments.kwargs["dataset_version_id"],
            self.record["dataset_version_id"],
        )
        self.assertEqual(
            arguments.kwargs["evaluation_protocol_id"],
            self.record["evaluation_protocol_id"],
        )
        self.assertIs(arguments.kwargs["assessment_store"], self.store)
        self.assertNotIn("llm_client", arguments.kwargs)

    def test_changed_seed_starts_no_search(self):
        for seed in (18, True):
            with self.subTest(seed=seed), patch(GATE) as gate:
                with self.assertRaisesRegex(ValueError, "seed"):
                    self.search(random_seed=seed)
                gate.assert_not_called()

    def test_selected_parents_and_search_inputs_are_independent(self):
        original_record = deepcopy(self.record)
        original_X = self.X.copy(deep=True)
        original_y = self.y.copy(deep=True)
        parents = select_critic_search_parents(self.record, self.review)
        parents[0]["model"]["hyperparameters"]["C"] = 999

        def mutate(parents, X, y, **kwargs):
            parents.clear()
            X.iloc[0, 0] = 999
            y.iloc[0] = 999
            return {"search_result": {}}

        with patch(GATE, side_effect=mutate):
            output = self.search()
        self.assertEqual(self.record, original_record)
        pd.testing.assert_frame_equal(self.X, original_X)
        pd.testing.assert_series_equal(self.y, original_y)
        self.assertEqual(len(output["initial_parents"]), 1)

    def test_response_links_source_and_disallows_promotion(self):
        with patch(GATE, return_value={"search_result": {}}):
            output = self.search()
        self.assertEqual(
            output["source_comparison"], self.review["source_comparison"]
        )
        self.assertFalse(output["promotion_allowed"])
        self.assertEqual(output["critic_review"], self.review)


if __name__ == "__main__":
    unittest.main()
