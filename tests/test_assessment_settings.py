import unittest
from unittest.mock import patch

import pandas as pd

from backend.agents.data_scientist import assess_classification_dataset


class AssessmentSettingsTests(unittest.TestCase):
    def setUp(self):
        self.X = pd.DataFrame({"value": range(8)})
        self.y = pd.Series([0, 1] * 4, name="target")

    def test_invalid_fraction_starts_no_profiling(self):
        with patch(
            "backend.agents.data_scientist.profile_classification_dataset"
        ) as profile:
            for fraction in (
                True, 0, 1, -0.1, float("nan"), float("inf"), "0.2", None
            ):
                with self.subTest(fraction=fraction):
                    with self.assertRaises(ValueError):
                        assess_classification_dataset(
                            self.X, self.y, validation_fraction=fraction
                        )
        profile.assert_not_called()

    def test_invalid_seed_starts_no_profiling(self):
        with patch(
            "backend.agents.data_scientist.profile_classification_dataset"
        ) as profile:
            for seed in (True, -1, 2**32, 1.5, "42", None):
                with self.subTest(seed=seed):
                    with self.assertRaises(ValueError):
                        assess_classification_dataset(
                            self.X, self.y, random_seed=seed
                        )
        profile.assert_not_called()


if __name__ == "__main__":
    unittest.main()
