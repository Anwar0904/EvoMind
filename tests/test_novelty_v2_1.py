import copy
import json
import unittest
from sklearn.datasets import load_iris
from backend.evolution import discovery_v2_1 as d
from backend.evolution.novelty_v2_1 import proposal_novelty
from backend.evaluation.research_variants_v2_1 import run_variant


class NoveltyTests(unittest.TestCase):
    def test_complete_deterministic_and_independent_context(self):
        grid = d.search_space()
        known = [d.digest(s) for s in grid[:20]]
        before = copy.deepcopy(grid)
        a = proposal_novelty(grid, known)
        b = proposal_novelty(
            list(reversed(grid)), list(reversed(known))
        )
        self.assertEqual(a, b)
        self.assertEqual(
            {d.digest(s) for s in a["excluded_configurations"]},
            set(known),
        )
        for spec in a["excluded_configurations"]:
            self.assertEqual(
                set(spec),
                {"model", "parameters", "imputer", "scaler", "features"},
            )
        a["excluded_configurations"][0]["parameters"].clear()
        self.assertEqual(grid, before)

    def test_unknown_ids_and_duplicate_grid_rejected(self):
        grid = d.search_space()
        with self.assertRaises(ValueError):
            proposal_novelty(grid, {"unknown"})
        with self.assertRaises(ValueError):
            proposal_novelty(grid + [grid[0]], set())

    def test_both_proposal_arms_get_same_score_free_exclusions(self):
        data = load_iris(as_frame=True)
        controls = dict(
            numeric_columns=list(data.data), categorical_columns=[],
            seed=17, folds=3, max_fits=18, max_calls=1,
        )
        prompts = []
        class Client:
            def generate(self, prompt, **kwargs):
                payload = json.loads(prompt)
                prompts.append(payload)
                excluded = {
                    d.digest(s)
                    for s in payload["excluded_configurations"]
                }
                return json.dumps(next(
                    s for s in d.search_space()
                    if d.digest(s) not in excluded
                ))
        for variant in (
            "proposal_without_feedback", "proposal_with_feedback"
        ):
            result = run_variant(
                data.data, data.target, variant=variant,
                client=Client(), **controls,
            )
            self.assertEqual(result["actual_calls"], 1)
            self.assertEqual(result["selection_opportunities"], 1)
            self.assertEqual(
                result["decisions"][0]["status"], "accepted"
            )
            self.assertEqual(
                {d.digest(s) for s in prompts[-1]["excluded_configurations"]},
                {r["candidate_id"] for r in result["records"][:5]},
            )
        self.assertEqual(
            prompts[0]["excluded_configurations"],
            prompts[1]["excluded_configurations"],
        )
        self.assertEqual(
            prompts[0]["instruction"], prompts[1]["instruction"]
        )
        self.assertEqual(prompts[0]["feedback"], [])
        self.assertTrue(prompts[1]["feedback"])

    def test_oversized_context_skips_without_call_or_extra_opportunity(self):
        data = load_iris(as_frame=True)
        class NeverCall:
            def generate(self, *args, **kwargs):
                raise AssertionError("Must not call provider")
        result = run_variant(
            data.data, data.target,
            variant="proposal_with_feedback", client=NeverCall(),
            numeric_columns=list(data.data), categorical_columns=[],
            seed=17, folds=3, max_fits=18, max_calls=1,
            max_request_bytes=1,
        )
        self.assertEqual(result["actual_calls"], 0)
        self.assertEqual(result["selection_opportunities"], 1)
        self.assertEqual(
            result["decisions"][0]["reason"], "request_too_large"
        )


if __name__ == "__main__":
    unittest.main()
