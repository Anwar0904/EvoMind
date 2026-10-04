from copy import deepcopy
import json
from pathlib import Path
import unittest

from backend.agents.comparison_execution import memory_record_hash
from backend.evolution.search_space import classification_search_space
from backend.ml.validation import validate_pipeline


ROOT = Path(__file__).resolve().parents[1]


class ClassificationSearchSpaceTests(unittest.TestCase):
    def setUp(self):
        self.reference = json.loads(
            (ROOT / "contracts/examples/pipeline.v1.json").read_text(
                encoding="utf-8"
            )
        )
        self.reference["model"]["hyperparameters"]["max_iter"] = 5000

    def test_both_families_have_valid_unique_candidates(self):
        space = classification_search_space(self.reference)
        self.assertEqual(space["family_counts"], {
            "logistic_regression": 20, "random_forest": 648,
        })
        self.assertEqual(space["candidate_count"], 668)
        identifiers = {
            memory_record_hash(item) for item in space["candidates"]
        }
        self.assertEqual(len(identifiers), 668)
        for candidate in space["candidates"]:
            self.assertFalse(validate_pipeline(candidate))
        self.assertEqual(space["candidates"][0], self.reference)

    def test_fixed_controls_hold_across_every_candidate(self):
        space = classification_search_space(
            self.reference, forest_random_state=17,
        )
        for candidate in space["candidates"]:
            parameters = candidate["model"]["hyperparameters"]
            if candidate["model"]["name"] == "logistic_regression":
                self.assertEqual(parameters["max_iter"], 5000)
            else:
                self.assertEqual(parameters["random_state"], 17)
            self.assertEqual(
                candidate["preprocessing"]["categorical"],
                self.reference["preprocessing"]["categorical"],
            )

    def test_valid_off_grid_reference_is_preserved(self):
        self.reference["model"]["hyperparameters"]["C"] = 2.5
        space = classification_search_space(self.reference)
        self.assertEqual(space["family_counts"]["logistic_regression"], 24)
        self.assertEqual(space["candidate_count"], 672)
        self.assertEqual(space["candidates"][0], self.reference)

    def test_reports_and_inputs_are_independent(self):
        original = deepcopy(self.reference)
        space = classification_search_space(self.reference)
        space["reference_pipelines"][0]["model"]["hyperparameters"]["C"] = 99
        space["candidates"][0]["model"]["hyperparameters"]["C"] = 88
        space["fixed_controls"]["categorical"]["encoder"] = "changed"
        self.assertEqual(self.reference, original)
        fresh = classification_search_space(self.reference)
        self.assertEqual(fresh["candidates"][0], original)
        self.assertEqual(fresh["reference_pipelines"][0], original)

    def test_forest_reference_and_seed_are_preserved(self):
        forest = classification_search_space(
            self.reference, forest_random_state=23,
        )["reference_pipelines"][1]
        space = classification_search_space(forest, forest_random_state=23)
        self.assertEqual(space["candidates"][0], forest)
        self.assertEqual(space["candidate_count"], 668)
        with self.assertRaises(ValueError):
            classification_search_space(forest, forest_random_state=42)

    def test_invalid_reference_and_seeds_are_rejected(self):
        with self.assertRaises(ValueError):
            classification_search_space({})
        for seed in (True, -1, 2**32, 1.5, "17"):
            with self.subTest(seed=seed):
                with self.assertRaises(ValueError):
                    classification_search_space(
                        self.reference, forest_random_state=seed,
                    )


if __name__ == "__main__":
    unittest.main()
