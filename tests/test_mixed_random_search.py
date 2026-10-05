from copy import deepcopy
import unittest

import test_random_search as random_tests
from backend.agents.comparison_execution import memory_record_hash
from backend.evolution.search_space import (
    classification_search_space,
    sample_classification_search_space,
)


class MixedRandomSearchTests(unittest.TestCase):
    def setUp(self):
        self.fixture = random_tests.RandomSearchTests(
            "test_exact_budget_and_controls_reach_workers"
        )
        self.fixture.setUp()
        self.space = classification_search_space(self.fixture.reference)

    def test_both_references_are_first_and_sampling_is_reproducible(self):
        first = sample_classification_search_space(self.space, random_seed=17)
        same = sample_classification_search_space(self.space, random_seed=17)
        other = sample_classification_search_space(self.space, random_seed=23)
        self.assertEqual(first[:2], self.space["reference_pipelines"])
        self.assertEqual(first, same)
        self.assertNotEqual(first[2:], other[2:])
        self.assertEqual(
            {memory_record_hash(item) for item in first},
            {memory_record_hash(item) for item in self.space["candidates"]},
        )
        self.assertEqual(
            len(first), len({memory_record_hash(item) for item in first}),
        )

    def test_mixed_search_respects_budget_and_records_space_identity(self):
        original = deepcopy(self.space)
        with self.fixture.worker(
            return_value=self.fixture.diagnostics
        ) as worker:
            result = self.fixture.run_search(
                search_space=self.space, max_evaluations=3,
            )
        self.assertEqual(worker.call_count, 3)
        self.assertEqual(result["total_evaluations"], 3)
        self.assertEqual(result["model_family"], "mixed")
        self.assertEqual(result["search_space"]["candidate_count"], 668)
        self.assertEqual(
            [item["pipeline"] for item in result["evaluations"][:2]],
            self.space["reference_pipelines"],
        )
        self.assertEqual(self.space, original)
        self.assertEqual(len(result["search_space"]["space_sha256"]), 64)

    def test_modified_grid_is_rejected_before_any_fit(self):
        for change in ("candidate", "count", "fixed_control"):
            space = deepcopy(self.space)
            if change == "candidate":
                space["candidates"].pop()
            elif change == "count":
                space["candidate_count"] += 1
            else:
                space["fixed_controls"]["logistic_max_iter"] += 1
            with self.subTest(change=change):
                with self.fixture.worker() as worker:
                    with self.assertRaises(ValueError):
                        self.fixture.run_search(search_space=space)
                worker.assert_not_called()

    def test_reference_mismatch_is_rejected_before_any_fit(self):
        self.fixture.reference["model"]["hyperparameters"]["C"] = 2.5
        with self.fixture.worker() as worker:
            with self.assertRaisesRegex(ValueError, "Reference differs"):
                self.fixture.run_search(search_space=self.space)
        worker.assert_not_called()

    def test_invalid_sampling_seed_is_rejected(self):
        for seed in (True, -1, 2**32, 1.5, "17"):
            with self.subTest(seed=seed):
                with self.assertRaises(ValueError):
                    sample_classification_search_space(
                        self.space, random_seed=seed,
                    )


if __name__ == "__main__":
    unittest.main()
