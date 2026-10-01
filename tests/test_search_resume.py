import unittest
from copy import deepcopy
from unittest.mock import Mock, patch

import test_resume_inputs as resume_fixtures

from backend.evolution.checkpoints import build_search_checkpoint
from backend.evolution.lineage import pipeline_id
from backend.evolution.search import run_population_search
from backend.ml.fingerprints import fingerprint_classification_data


class PauseSearch(RuntimeError):
    pass


class SearchResumeTests(unittest.TestCase):
    def setUp(self):
        fixture = resume_fixtures.ResumeInputTests(
            "test_matching_inputs_return_independent_saved_state"
        )
        fixture.setUp()
        self.parent = fixture.parent
        self.X = fixture.X
        self.y = fixture.y
        self.options = deepcopy(fixture.configuration)
        self.search_id = fixture.checkpoint["search_id"]

    def evaluate(self, pipelines, *args, **kwargs):
        return {
            "ranked": [
                {
                    "pipeline": deepcopy(pipeline),
                    "metrics": {"accuracy": 0.8, "f1_macro": 0.8},
                    "converged": True,
                    "warnings": [],
                }
                for pipeline in pipelines
            ],
            "failures": [],
        }

    def search(self, **extra):
        return run_population_search(
            [self.parent], self.X, self.y,
            **self.options,
            **extra,
        )

    def record(self, state):
        return build_search_checkpoint(
            state,
            search_id=self.search_id,
            dataset_version_id="development-dataset-v1",
            evaluation_protocol_id="holdout-v1",
            configuration={
                **self.options,
                "data_fingerprints": {
                    "development": fingerprint_classification_data(self.X, self.y)
                },
            },
        )

    def capture(self, evaluator=None):
        records = []

        def save_then_pause(state):
            records.append(self.record(state))
            raise PauseSearch()

        with patch(
            "backend.evolution.search.evaluate_population",
            side_effect=self.evaluate if evaluator is None else evaluator,
        ):
            with self.assertRaises(PauseSearch):
                self.search(on_checkpoint=save_then_pause)
        return records[0]

    def test_resume_matches_uninterrupted_history_without_retraining_cache(self):
        with patch(
            "backend.evolution.search.evaluate_population",
            side_effect=self.evaluate,
        ):
            baseline = self.search()

        checkpoint = self.capture()
        original = deepcopy(checkpoint)
        evaluated = []

        def evaluate(pipelines, *args, **kwargs):
            evaluated.extend(pipeline_id(item) for item in pipelines)
            return self.evaluate(pipelines, *args, **kwargs)

        with patch(
            "backend.evolution.search.evaluate_population",
            side_effect=evaluate,
        ):
            resumed = self.search(resume_checkpoint=checkpoint)

        cached = {
            pipeline_id(entry["pipeline"])
            for entry in checkpoint["state"]["measured"]
        }
        self.assertFalse(cached.intersection(evaluated))
        self.assertEqual(resumed["history"], baseline["history"])
        self.assertEqual(
            resumed["total_evaluations"], baseline["total_evaluations"]
        )
        self.assertEqual(resumed["best_pipeline"], baseline["best_pipeline"])
        self.assertEqual(checkpoint, original)

    def test_failed_cached_configuration_is_not_retried(self):
        def fail_one(pipelines, *args, **kwargs):
            report = self.evaluate(pipelines)
            failed = report["ranked"].pop()
            report["failures"].append({
                "pipeline": failed["pipeline"],
                "error": "Worker timed out",
            })
            return report

        checkpoint = self.capture(fail_one)
        failed_ids = {
            pipeline_id(entry["pipeline"])
            for entry in checkpoint["state"]["failed"]
        }
        evaluated = []

        def evaluate(pipelines, *args, **kwargs):
            evaluated.extend(pipeline_id(item) for item in pipelines)
            return self.evaluate(pipelines, *args, **kwargs)

        with patch(
            "backend.evolution.search.evaluate_population",
            side_effect=evaluate,
        ):
            self.search(resume_checkpoint=checkpoint)

        self.assertTrue(failed_ids)
        self.assertFalse(failed_ids.intersection(evaluated))

    def test_exhausted_evaluation_budget_starts_no_generation(self):
        self.options["max_evaluations"] = 2
        checkpoint = self.capture()
        with patch(
            "backend.evolution.search.build_next_population"
        ) as build:
            result = self.search(resume_checkpoint=checkpoint)
        build.assert_not_called()
        self.assertEqual(result["stop_reason"], "max_evaluations")
        self.assertEqual(result["total_evaluations"], 2)

    def test_completed_generation_budget_starts_no_generation(self):
        self.options["max_generations"] = 1
        checkpoint = self.capture()
        with patch(
            "backend.evolution.search.build_next_population"
        ) as build:
            result = self.search(resume_checkpoint=checkpoint)
        build.assert_not_called()
        self.assertEqual(result["stop_reason"], "max_generations")
        self.assertEqual(len(result["history"]), 1)

    def test_exhausted_time_budget_starts_no_generation(self):
        self.options["search_timeout_seconds"] = 10
        checkpoint = self.capture()
        checkpoint["state"]["duration_seconds"] = 10
        with patch(
            "backend.evolution.search.build_next_population"
        ) as build:
            result = self.search(resume_checkpoint=checkpoint)
        build.assert_not_called()
        self.assertEqual(result["stop_reason"], "search_timeout")
        self.assertGreaterEqual(result["duration_seconds"], 10)

    def test_only_remaining_active_time_is_available(self):
        self.options["search_timeout_seconds"] = 10
        checkpoint = self.capture()
        checkpoint["state"]["duration_seconds"] = 4

        with patch(
            "backend.evolution.search.perf_counter", return_value=100
        ), patch(
            "backend.evolution.search.evaluate_population",
            side_effect=self.evaluate,
        ) as evaluate:
            result = self.search(resume_checkpoint=checkpoint)

        self.assertTrue(evaluate.called)
        for call in evaluate.call_args_list:
            self.assertEqual(call.kwargs["deadline_at"], 106)
        self.assertEqual(result["duration_seconds"], 4)

    def test_changed_data_starts_no_generation(self):
        checkpoint = self.capture()
        self.X.loc[0, "value"] = 99.0
        with patch(
            "backend.evolution.search.build_next_population"
        ) as build:
            with self.assertRaises(ValueError):
                self.search(resume_checkpoint=checkpoint)
        build.assert_not_called()

    def test_llm_client_is_rejected_before_work(self):
        checkpoint = self.capture()
        client = Mock()
        with patch(
            "backend.evolution.search.build_next_population"
        ) as build:
            with self.assertRaises(ValueError):
                self.search(resume_checkpoint=checkpoint, llm_client=client)
        build.assert_not_called()
        client.generate.assert_not_called()


    def test_crossover_resume_matches_uninterrupted_search(self):
        other = deepcopy(self.parent)
        other["model"]["hyperparameters"]["C"] = 10.0
        other["preprocessing"]["numeric"]["scaler"] = "none"
        initial = [self.parent, other]
        self.options["crossover_per_pair"] = 1
        self.options["survivor_count"] = 2

        def run(**extra):
            return run_population_search(
                initial, self.X, self.y,
                **self.options,
                **extra,
            )

        with patch(
            "backend.evolution.search.evaluate_population",
            side_effect=self.evaluate,
        ):
            baseline = run()

        records = []

        def save_then_pause(state):
            records.append(self.record(state))
            raise PauseSearch()

        with patch(
            "backend.evolution.search.evaluate_population",
            side_effect=self.evaluate,
        ):
            with self.assertRaises(PauseSearch):
                run(on_checkpoint=save_then_pause)

        checkpoint = records[0]
        self.assertTrue(any(
            event["operator"] == "crossover"
            for event in checkpoint["state"]["history"][0]["lineage"]
        ))

        with patch(
            "backend.evolution.search.evaluate_population",
            side_effect=self.evaluate,
        ):
            resumed = run(resume_checkpoint=checkpoint)

        self.assertEqual(resumed["history"], baseline["history"])
        self.assertEqual(
            resumed["total_evaluations"], baseline["total_evaluations"]
        )
        self.assertEqual(resumed["best_pipeline"], baseline["best_pipeline"])


if __name__ == "__main__":
    unittest.main()
