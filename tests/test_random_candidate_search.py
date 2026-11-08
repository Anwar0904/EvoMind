from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
import pandas as pd

from backend.evolution.search_space import classification_search_space
from backend.evolution.candidate_search import run_candidate_selection_search
from backend.evolution.random_candidate_search import (
    run_random_candidate_selection_search,
    validate_random_candidate_selection_result,
)
from backend.evolution.candidate_records import (
    build_candidate_search_record,
    save_candidate_search_record,
    load_candidate_search_record,
)
from backend.memory.assessment_records import memory_record_hash


class RandomCandidateSearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        reference = json.loads(
            (root / "contracts/examples/pipeline.v1.json").read_text()
        )
        reference["model"]["hyperparameters"].update(C=1.0, max_iter=5000)
        cls.space = classification_search_space(reference)

    def run_search(self, guided=False, **overrides):
        evaluated = []

        def evaluate(pipelines, X, y, **options):
            evaluated.extend(deepcopy(pipelines))
            return {
                "ranked": [
                    {
                        "pipeline": deepcopy(p),
                        "metrics": {"f1_macro": .5},
                        "converged": True,
                        "warnings": [],
                    }
                    for p in pipelines
                ],
                "failures": [],
                "attempted_evaluations": len(pipelines),
            }

        options = dict(
            numeric_columns=["x"],
            categorical_columns=[],
            max_evaluations=10,
            max_generations=4,
            search_timeout_seconds=1000,
            random_seed=17,
        )
        options.update(overrides)
        client = Mock()

        def choose(prompt, *, schema, timeout_seconds):
            data = json.loads(prompt.split("\n", 1)[1])
            return json.dumps({
                "pool_sha256": data["pool_sha256"],
                "candidate_id": data["candidates"][0]["candidate_id"],
            })

        client.generate.side_effect = choose
        with patch(
            "backend.evolution.candidate_search.evaluate_population",
            side_effect=evaluate,
        ):
            X = pd.DataFrame({"x": [0., 1., 2., 3.]})
            y = pd.Series([0, 1, 0, 1])
            if guided:
                result = run_candidate_selection_search(
                    self.space, X, y, client=client, **options
                )
            else:
                result = run_random_candidate_selection_search(
                    self.space, X, y, **options
                )
        if not guided:
            client.generate.assert_not_called()
        return result, evaluated

    def test_zero_provider_calls_separate_attempts_and_origin(self):
        result, evaluated = self.run_search()
        self.assertEqual(result["model_calls"], 0)
        self.assertEqual(result["selection_attempts"], 2)
        self.assertEqual(result["total_evaluations"], len(evaluated))
        self.assertEqual(
            len({memory_record_hash(p) for p in evaluated}), len(evaluated)
        )
        origins = [
            e["selection_origin"]
            for e in result["history"] if e["selection_origin"]
        ]
        self.assertTrue(origins)
        self.assertTrue(all(
            o["operator"] == "random_candidate_selection"
            and o["parent_ids"] == []
            for o in origins
        ))
        validate_random_candidate_selection_result(result, self.space)

    def test_first_scheduled_pool_and_budget_match_guided_arm(self):
        random, _ = self.run_search()
        guided, _ = self.run_search(guided=True)
        a = next(e for e in random["history"] if e["selection"])
        b = next(e for e in guided["history"] if e["selection"])
        self.assertEqual(a["guidance_schedule"], b["guidance_schedule"])
        self.assertEqual(a["actual_evaluation_cap"], b["actual_evaluation_cap"])
        self.assertEqual(
            a["selection"]["feedback_sha256"],
            b["selection"]["feedback_sha256"],
        )
        self.assertEqual(
            a["selection"]["selection"]["pool"],
            b["selection"]["selection"]["pool"],
        )

    def test_fixed_inputs_reproduce_decisions(self):
        a, _ = self.run_search(selection_seed=91)
        b, _ = self.run_search(selection_seed=91)
        choices = lambda r: [
            e["selection"]["candidate_id"]
            for e in r["history"] if e["selection"]
        ]
        self.assertEqual(choices(a), choices(b))

    def test_two_fit_budget_starts_no_selection(self):
        result, evaluated = self.run_search(max_evaluations=2)
        self.assertEqual(len(evaluated), 2)
        self.assertEqual(result["selection_attempts"], 0)
        self.assertEqual(result["model_calls"], 0)

    def test_single_decision_budget_is_enforced(self):
        result, _ = self.run_search(max_selections=1)
        self.assertEqual(result["selection_attempts"], 1)
        self.assertLessEqual(result["total_evaluations"], 10)

    def test_bad_controls_are_rejected(self):
        for options in (
            {"selection_seed": True},
            {"selection_seed": -1},
            {"max_selections": 0},
            {"client": Mock()},
            {"max_calls": 2},
        ):
            with self.assertRaises(ValueError):
                self.run_search(**options)

    def test_rehashed_false_call_count_or_random_choice_is_rejected(self):
        result, _ = self.run_search()
        for field in ("model_calls", "choice"):
            changed = deepcopy(result)
            if field == "model_calls":
                changed["model_calls"] = 1
            else:
                inner = next(
                    e["selection"]["selection"]
                    for e in changed["history"] if e["selection"]
                )
                inner["random_choice"]["candidate_id"] = "wrong"
            changed.pop("result_sha256")
            changed["result_sha256"] = memory_record_hash(changed)
            with self.assertRaises(ValueError):
                validate_random_candidate_selection_result(changed, self.space)

    def test_random_results_roundtrip_in_research_records(self):
        result, _ = self.run_search()
        context = {
            "started_at": "2026-01-01T00:00:00+00:00",
            "dataset": {
                "version_id": "mock",
                "content_sha256": "a" * 64,
                "partitions_sha256": "b" * 64,
            },
            "protocol": {"id": "mock"},
            "provider": {"name": "none", "model": "none", "settings": {}},
            "environment": {"mock": True},
            "code_provenance": {"mock": True},
        }
        record = build_candidate_search_record(
            result, self.space, context=context
        )
        with tempfile.TemporaryDirectory() as root:
            save_candidate_search_record(record, root)
            self.assertEqual(
                load_candidate_search_record(root, record["record_sha256"]),
                record,
            )


if __name__ == "__main__":
    unittest.main()
