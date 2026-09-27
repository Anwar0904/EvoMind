import unittest

import pandas as pd

from backend.evaluation.splitting import split_classification_data


class ClassificationSplitTests(unittest.TestCase):
    def setUp(self):
        self.X = pd.DataFrame({
            "age": list(range(20, 40)),
            "city": ["A", "B"] * 10,
        })
        self.y = pd.Series([0, 1] * 10, name="outcome")

    def test_partition_sizes(self):
        split = split_classification_data(self.X, self.y)
        self.assertEqual(len(split.X_train), 16)
        self.assertEqual(len(split.X_validation), 4)

    def test_disjoint_and_complete_partitions(self):
        split = split_classification_data(self.X, self.y)

        training = set(split.X_train.index)
        validation = set(split.X_validation.index)

        self.assertTrue(training.isdisjoint(validation))
        self.assertEqual(training | validation, set(self.X.index))

    def test_original_feature_label_pairs_are_preserved(self):
        split = split_classification_data(self.X, self.y)

        for X_part, y_part in (
            (split.X_train, split.y_train),
            (split.X_validation, split.y_validation),
        ):
            self.assertTrue(X_part.index.equals(y_part.index))
            pd.testing.assert_frame_equal(
                X_part, self.X.loc[X_part.index]
            )
            pd.testing.assert_series_equal(
                y_part, self.y.loc[X_part.index]
            )

    def test_same_seed_reproduces_split(self):
        first = split_classification_data(self.X, self.y, random_seed=42)
        second = split_classification_data(self.X, self.y, random_seed=42)

        pd.testing.assert_frame_equal(first.X_train, second.X_train)
        pd.testing.assert_frame_equal(
            first.X_validation, second.X_validation
        )
        pd.testing.assert_series_equal(first.y_train, second.y_train)
        pd.testing.assert_series_equal(
            first.y_validation, second.y_validation
        )

    def test_both_classes_present(self):
        split = split_classification_data(self.X, self.y)
        self.assertEqual(set(split.y_train), {0, 1})
        self.assertEqual(set(split.y_validation), {0, 1})

    def test_original_inputs_unchanged(self):
        X_before = self.X.copy(deep=True)
        y_before = self.y.copy(deep=True)

        split_classification_data(self.X, self.y)

        pd.testing.assert_frame_equal(self.X, X_before)
        pd.testing.assert_series_equal(self.y, y_before)

    def test_invalid_fractions_rejected(self):
        for fraction in (0, 1, -0.2, 1.2, True, "0.2", float("nan")):
            with self.subTest(fraction=fraction):
                with self.assertRaises(ValueError):
                    split_classification_data(
                        self.X,
                        self.y,
                        validation_fraction=fraction,
                    )

    def test_invalid_seeds_rejected(self):
        for seed in (-1, 4294967296, True, 1.5, "42"):
            with self.subTest(seed=seed):
                with self.assertRaises(ValueError):
                    split_classification_data(
                        self.X, self.y, random_seed=seed
                    )

    def test_class_with_one_row_rejected(self):
        y = pd.Series([0] * 19 + [1], name="outcome")

        with self.assertRaisesRegex(ValueError, "at least two"):
            split_classification_data(self.X, y)

    def test_partition_too_small_rejected(self):
        with self.assertRaisesRegex(ValueError, "enough rows"):
            split_classification_data(
                self.X,
                self.y,
                validation_fraction=0.01,
            )


if __name__ == "__main__":
    unittest.main()