import unittest

import pandas as pd
from pandas.testing import assert_frame_equal, assert_series_equal

from backend.evaluation.test_partition import reserve_classification_test_set


class TestPartitionTests(unittest.TestCase):
    def setUp(self):
        self.X = pd.DataFrame(
            {"value": range(100)},
            index=range(1000, 1100),
        )
        self.y = pd.Series(
            [0, 1] * 50,
            index=self.X.index,
            name="target",
        )

    def test_partitions_are_disjoint_and_cover_all_rows(self):
        split = reserve_classification_test_set(
            self.X, self.y, test_fraction=0.2
        )
        development = set(split.X_development.index)
        test = set(split.X_test.index)

        self.assertFalse(development & test)
        self.assertEqual(development | test, set(self.X.index))
        self.assertEqual(len(split.X_development), 80)
        self.assertEqual(len(split.X_test), 20)

    def test_labels_remain_aligned_and_classes_are_retained(self):
        split = reserve_classification_test_set(self.X, self.y)

        self.assertTrue(
            split.X_development.index.equals(split.y_development.index)
        )
        self.assertTrue(split.X_test.index.equals(split.y_test.index))
        self.assertEqual(set(split.y_development), {0, 1})
        self.assertEqual(set(split.y_test), {0, 1})
        assert_series_equal(
            split.y_test, self.y.loc[split.X_test.index]
        )

    def test_same_seed_reproduces_both_partitions(self):
        first = reserve_classification_test_set(
            self.X, self.y, random_seed=7
        )
        second = reserve_classification_test_set(
            self.X, self.y, random_seed=7
        )

        assert_frame_equal(first.X_development, second.X_development)
        assert_frame_equal(first.X_test, second.X_test)
        assert_series_equal(first.y_development, second.y_development)
        assert_series_equal(first.y_test, second.y_test)

    def test_partitions_do_not_modify_original_inputs(self):
        original_X = self.X.copy(deep=True)
        original_y = self.y.copy(deep=True)
        split = reserve_classification_test_set(self.X, self.y)
        split.X_development.iloc[0, 0] = -999
        split.X_test.iloc[0, 0] = -888
        split.y_development.iloc[0] = 99
        split.y_test.iloc[0] = 88

        assert_frame_equal(self.X, original_X)
        assert_series_equal(self.y, original_y)

    def test_invalid_test_fraction_is_rejected(self):
        for fraction in (0, 1, -0.1, True, float("nan"), "0.2"):
            with self.subTest(fraction=fraction):
                with self.assertRaises(ValueError):
                    reserve_classification_test_set(
                        self.X, self.y, test_fraction=fraction
                    )

    def test_too_rare_class_is_rejected(self):
        labels = self.y.copy()
        labels[:] = 0
        labels.iloc[0] = 1

        with self.assertRaises(ValueError):
            reserve_classification_test_set(self.X, labels)


if __name__ == "__main__":
    unittest.main()
