import unittest
from unittest.mock import patch

import pandas as pd

from backend.agents.assessed_search import (
    AssessmentSearchBlocked,
    run_assessed_population_search,
)


class AssessedSearchTests(unittest.TestCase):
    def setUp(self):
        self.X = pd.DataFrame({"value": range(10, 90, 10)})
        self.y = pd.Series([0, 1] * 4, name="target")
        self.parents = [{"test_parent": True}]
        self.options = {
            "offspring_per_parent": 1,
            "survivor_count": 1,
            "max_generations": 2,
            "timeout_seconds": 5,
            "validation_fraction": 0.5,
            "random_seed": 42,
        }

    def run_search(self, X=None, y=None, **extra):
        return run_assessed_population_search(
            self.parents,
            self.X if X is None else X,
            self.y if y is None else y,
            **{**self.options, **extra},
        )

    @patch("backend.agents.assessed_search.run_population_search")
    def test_eligible_search_uses_recommended_columns(self, search):
        search.return_value = {"test_result": True}
        output = self.run_search(
            X=self.X.assign(constant=["same"] * 8)
        )

        self.assertEqual(output["assessment"]["status"], "eligible_for_search")
        self.assertEqual(output["search_result"], {"test_result": True})
        search.assert_called_once()
        self.assertEqual(search.call_args.kwargs["numeric_columns"], ["value"])
        self.assertEqual(search.call_args.kwargs["categorical_columns"], [])

    @patch("backend.agents.assessed_search.run_population_search")
    def test_target_copy_starts_no_search(self, search):
        with self.assertRaises(AssessmentSearchBlocked) as caught:
            self.run_search(X=self.X.assign(copy=self.y))

        self.assertEqual(caught.exception.assessment["status"], "blocked")
        search.assert_not_called()

    @patch("backend.agents.assessed_search.run_population_search")
    def test_review_concern_starts_no_search(self, search):
        with self.assertRaises(AssessmentSearchBlocked) as caught:
            self.run_search(
                X=self.X.assign(code=[f"record-{i}" for i in range(8)])
            )

        self.assertEqual(
            caught.exception.assessment["status"], "review_required"
        )
        search.assert_not_called()

    @patch("backend.agents.assessed_search.run_population_search")
    def test_rare_class_starts_no_search(self, search):
        with self.assertRaises(AssessmentSearchBlocked):
            self.run_search(
                y=pd.Series([0] * 7 + [1], name="target")
            )

        search.assert_not_called()

    @patch("backend.agents.assessed_search.run_population_search")
    def test_invalid_target_starts_no_search(self, search):
        y = self.y.astype(float)
        y.iloc[0] = None

        with self.assertRaises(ValueError):
            self.run_search(y=y)

        search.assert_not_called()

    @patch("backend.agents.assessed_search.run_population_search")
    def test_search_controls_are_forwarded(self, search):
        callback = lambda state: None
        client = object()
        checkpoint = {"test_checkpoint": {"generation": 1}}

        self.run_search(
            max_evaluations=6,
            search_timeout_seconds=30,
            crossover_per_pair=2,
            llm_client=client,
            objective="Improve validation macro F1",
            on_checkpoint=callback,
            resume_checkpoint=checkpoint,
        )

        options = search.call_args.kwargs
        self.assertEqual(options["max_evaluations"], 6)
        self.assertEqual(options["search_timeout_seconds"], 30)
        self.assertEqual(options["crossover_per_pair"], 2)
        self.assertIs(options["llm_client"], client)
        self.assertIs(options["on_checkpoint"], callback)
        self.assertEqual(options["resume_checkpoint"], checkpoint)
        self.assertIsNot(options["resume_checkpoint"], checkpoint)

    @patch("backend.agents.assessed_search.run_population_search")
    def test_search_receives_independent_inputs(self, search):
        original_X = self.X.copy(deep=True)
        original_y = self.y.copy(deep=True)

        def mutate_inputs(parents, X, y, **options):
            parents[0]["test_parent"] = False
            X.iloc[0, 0] = 999
            y.iloc[0] = 999
            return {"test_result": True}

        search.side_effect = mutate_inputs
        self.run_search()

        self.assertEqual(self.parents, [{"test_parent": True}])
        pd.testing.assert_frame_equal(self.X, original_X)
        pd.testing.assert_series_equal(self.y, original_y)


if __name__ == "__main__":
    unittest.main()
