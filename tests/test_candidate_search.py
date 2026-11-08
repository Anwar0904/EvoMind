from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import Mock, patch
import pandas as pd

from backend.ai.candidate_selector import CandidateIDSelector
from backend.evolution.candidate_search import (
    run_candidate_selection_search, validate_candidate_selection_result,
)
from backend.evolution.lineage import pipeline_id
from backend.evolution.search_space import classification_search_space
from backend.agents.comparison_execution import memory_record_hash


ROOT = Path(__file__).resolve().parents[1]


class CandidateSearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        reference = json.loads((ROOT / "contracts/examples/pipeline.v1.json").read_text())
        reference["model"]["hyperparameters"].update(C=1.0, max_iter=5000)
        cls.space = classification_search_space(reference)

    def setUp(self):
        self.evaluated, self.calls = [], []
        self.clock = 100.0
        self.advance_after_provider = False
        self.fail_fits = False
        self.fail_provider = False
        self.provider = Mock()

        def choose(prompt, *, schema, timeout_seconds):
            data = json.loads(prompt.split("\n", 1)[1])
            self.calls.append({"data": data, "timeout": timeout_seconds,
                               "evaluations_seen": len(self.evaluated)})
            if self.advance_after_provider:
                self.clock = 2000.0
            if self.fail_provider:
                raise TimeoutError("mock provider error")
            return json.dumps({"pool_sha256": data["pool_sha256"],
                               "candidate_id": data["candidates"][0]["candidate_id"]})

        self.provider.generate.side_effect = choose

    def evaluate(self, pipelines, X, y, **options):
        self.assertEqual(options["deadline_at"], 1100.0)
        ranked, failures = [], []
        for item in pipelines:
            self.evaluated.append(deepcopy(item))
            if self.fail_fits:
                failures.append({"pipeline": deepcopy(item), "error": "mock fit failure"})
            else:
                # Synthetic score exercises orchestration, not model quality.
                score = 0.5 + (len(self.evaluated) % 5) / 20
                ranked.append({"pipeline": deepcopy(item),
                               "metrics": {"accuracy": score, "f1_macro": score},
                               "converged": True, "warnings": []})
        ranked.sort(key=lambda item: item["metrics"]["f1_macro"], reverse=True)
        return {"ranked": ranked, "failures": failures,
                "attempted_evaluations": len(pipelines)}

    def run_search(self, **overrides):
        options = dict(client=self.provider, numeric_columns=["x"],
                       categorical_columns=[], max_evaluations=12, max_generations=5,
                       search_timeout_seconds=1000, timeout_seconds=30,
                       max_calls=2, call_timeout_seconds=2000, random_seed=17)
        options.update(overrides)
        with patch("backend.evolution.candidate_search.evaluate_population", side_effect=self.evaluate), \
             patch("backend.evolution.candidate_search.perf_counter", side_effect=lambda: self.clock), \
             patch("backend.ai.candidate_selector.perf_counter", side_effect=lambda: self.clock), \
             patch("backend.evolution.feedback_candidate_selector.perf_counter", side_effect=lambda: self.clock):
            return run_candidate_selection_search(
                self.space, pd.DataFrame({"x": [0., 1., 2., 3.]}),
                pd.Series([0, 1, 0, 1]), **options)

    def test_real_evolution_with_mock_fits_and_provider_respects_caps(self):
        result = self.run_search()
        self.assertLessEqual(result["total_evaluations"], 12)
        self.assertLessEqual(result["model_calls"], 2)
        self.assertEqual(result["total_evaluations"], len(self.evaluated))
        self.assertEqual(result["model_calls"], len(self.calls))
        self.assertTrue(self.calls)
        self.assertGreater(self.calls[0]["evaluations_seen"], 0)
        self.assertEqual(len({pipeline_id(p) for p in self.evaluated}), len(self.evaluated))
        validate_candidate_selection_result(result, self.space)

    def test_selected_pipeline_gets_first_available_fit_and_truthful_origin(self):
        result = self.run_search(max_generations=2, max_evaluations=8)
        generation = result["history"][1]
        self.assertEqual(generation["selection"]["status"], "ready")
        prior_fits = result["history"][0]["total_evaluations"]
        self.assertEqual(self.evaluated[prior_fits], generation["selection"]["pipeline"])
        self.assertEqual(generation["selection_origin"]["parent_ids"], [])
        self.assertEqual(generation["selection_origin"]["operator"], "llm_candidate_selection")
        selected = generation["selection"]["candidate_id"]
        prior_ids = {pipeline_id(p) for p in self.evaluated[:prior_fits]}
        self.assertNotIn(selected, prior_ids)
        self.assertNotIn(selected, {pipeline_id(p) for p in generation["evolution_candidates"]})

    def test_initial_fit_cap_exhaustion_starts_no_llm_call(self):
        result = self.run_search(max_evaluations=1)
        self.assertEqual(result["total_evaluations"], 1)
        self.assertEqual(result["stop_reason"], "max_evaluations")
        self.provider.generate.assert_not_called()

    def test_provider_failure_is_recorded_and_consumes_call_budget(self):
        self.fail_provider = True
        result = self.run_search(max_calls=1)
        self.assertEqual(result["model_calls"], 1)
        attempts = [entry["selection"] for entry in result["history"] if entry["selection"]]
        self.assertEqual(attempts[0]["status"], "provider_error")
        self.assertIsNone(attempts[0]["pipeline"])

    def test_deadline_after_provider_keeps_attempt_without_fit_or_origin(self):
        self.advance_after_provider = True
        result = self.run_search()
        self.assertEqual(result["stop_reason"], "search_timeout")
        self.assertEqual(result["model_calls"], 1)
        terminal = result["history"][-1]
        self.assertEqual(terminal["selection"]["status"], "deadline_exhausted")
        self.assertEqual(terminal["new_evaluations"], 0)
        self.assertIsNone(terminal["selection_origin"])
        self.assertEqual(self.calls[0]["timeout"], 1000.0)

    def test_expired_selector_deadline_starts_no_provider_call(self):
        selector = CandidateIDSelector(self.provider, self.space)
        with patch("backend.ai.candidate_selector.perf_counter", return_value=20):
            result = selector.select([], deadline_at=10)
        self.assertEqual(result["status"], "deadline_exhausted")
        self.assertEqual(result["model_calls"], 0)
        self.provider.generate.assert_not_called()

    def test_deadline_expiring_during_prompt_preparation_starts_no_call(self):
        selector = CandidateIDSelector(self.provider, self.space)
        with patch("backend.ai.candidate_selector.perf_counter", side_effect=[1, 11]):
            result = selector.select([], deadline_at=10)
        self.assertEqual(result["status"], "deadline_exhausted")
        self.assertEqual(result["model_calls"], 0)
        self.provider.generate.assert_not_called()

    def test_all_failed_fits_are_counted_and_search_stops_without_winner(self):
        self.fail_fits = True
        result = self.run_search()
        self.assertEqual(result["stop_reason"], "no_eligible_survivors")
        self.assertIsNone(result["best_pipeline"])
        self.assertEqual(result["total_evaluations"], len(self.evaluated))
        self.provider.generate.assert_not_called()

    def test_inputs_are_unchanged_and_result_hash_covers_payload(self):
        before = deepcopy(self.space)
        result = self.run_search()
        self.assertEqual(self.space, before)
        digest = result.pop("result_sha256")
        self.assertEqual(digest, memory_record_hash(result))

    def test_invalid_controls_start_no_provider_call(self):
        for changes in ({"max_evaluations": True}, {"max_generations": 0},
                        {"max_calls": 0}, {"pool_limit": 51},
                        {"search_timeout_seconds": float("inf")},
                        {"validation_fraction": 1}):
            with self.assertRaises(ValueError):
                self.run_search(**changes)
        self.provider.generate.assert_not_called()
        self.assertEqual(self.evaluated, [])

    def test_tampered_counts_and_selection_origins_fail_validation(self):
        result = self.run_search()
        for change in ("total", "origin"):
            modified = deepcopy(result)
            if change == "total":
                modified["total_evaluations"] += 1
            else:
                entry = next(item for item in modified["history"] if item["selection_origin"])
                entry["selection_origin"]["parent_ids"] = ["invented"]
            modified.pop("result_sha256")
            modified["result_sha256"] = memory_record_hash(modified)
            with self.assertRaises(ValueError):
                validate_candidate_selection_result(modified, self.space)

    def test_bad_evaluator_accounting_cannot_produce_a_result(self):
        with patch("backend.evolution.candidate_search.evaluate_population", return_value={
                "ranked": [], "failures": [], "attempted_evaluations": 1}):
            with self.assertRaises(ValueError):
                run_candidate_selection_search(
                    self.space, None, None, client=self.provider,
                    numeric_columns=[], categorical_columns=[],
                    max_evaluations=2, max_generations=2, search_timeout_seconds=1000)
        self.provider.generate.assert_not_called()


if __name__ == "__main__":
    unittest.main()
