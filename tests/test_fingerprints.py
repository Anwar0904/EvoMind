import unittest

import pandas as pd
from pandas.testing import assert_frame_equal, assert_series_equal

from backend.ml.fingerprints import fingerprint_classification_data


class FingerprintTests(unittest.TestCase):
    def setUp(self):
        self.X = pd.DataFrame(
            {
                "amount": [1.0, 2.0, 3.0, 4.0],
                "category": ["a", "b", "a", "b"],
            },
            index=[10, 11, 12, 13],
        )
        self.y = pd.Series(
            [0, 1, 0, 1], index=self.X.index, name="target"
        )

    def fingerprint(self, X=None, y=None):
        return fingerprint_classification_data(
            self.X if X is None else X,
            self.y if y is None else y,
        )

    def test_copies_have_same_fingerprint(self):
        first = self.fingerprint()
        second = self.fingerprint(self.X.copy(), self.y.copy())

        self.assertEqual(first, second)
        self.assertEqual(first["rows"], 4)
        self.assertEqual(first["feature_count"], 2)
        self.assertRegex(first["sha256"], r"^[0-9a-f]{64}$")

    def test_feature_change_alters_fingerprint(self):
        changed = self.X.copy()
        changed.loc[10, "amount"] = 9.0

        self.assertNotEqual(self.fingerprint(), self.fingerprint(changed))

    def test_target_change_alters_fingerprint(self):
        changed = self.y.copy()
        changed.loc[10] = 1

        self.assertNotEqual(
            self.fingerprint(), self.fingerprint(y=changed)
        )

    def test_row_order_change_alters_fingerprint(self):
        self.assertNotEqual(
            self.fingerprint(),
            self.fingerprint(self.X.iloc[::-1], self.y.iloc[::-1]),
        )

    def test_column_order_or_name_change_alters_fingerprint(self):
        variants = [
            self.X[["category", "amount"]],
            self.X.rename(columns={"amount": "price"}),
        ]
        for changed in variants:
            with self.subTest(columns=list(changed.columns)):
                self.assertNotEqual(
                    self.fingerprint(), self.fingerprint(changed)
                )

    def test_row_identifier_change_alters_fingerprint(self):
        changed_X = self.X.copy()
        changed_y = self.y.copy()
        changed_X.index = [20, 21, 22, 23]
        changed_y.index = changed_X.index

        self.assertNotEqual(
            self.fingerprint(), self.fingerprint(changed_X, changed_y)
        )

    def test_dtype_change_alters_fingerprint(self):
        changed = self.X.copy()
        changed["amount"] = changed["amount"].astype("int64")

        self.assertNotEqual(self.fingerprint(), self.fingerprint(changed))

    def test_categorical_metadata_change_alters_fingerprint(self):
        first = self.X.copy()
        second = self.X.copy()
        first["category"] = pd.Categorical(
            first["category"], categories=["a", "b"]
        )
        second["category"] = pd.Categorical(
            second["category"], categories=["a", "b", "unused"]
        )

        self.assertNotEqual(
            self.fingerprint(first), self.fingerprint(second)
        )

    def test_missing_values_are_supported_and_inputs_preserved(self):
        self.X.loc[10, "amount"] = float("nan")
        self.X.loc[11, "category"] = None
        original_X = self.X.copy(deep=True)
        original_y = self.y.copy(deep=True)

        self.assertEqual(
            self.fingerprint(), self.fingerprint(self.X.copy(), self.y.copy())
        )
        assert_frame_equal(self.X, original_X)
        assert_series_equal(self.y, original_y)

    def test_numeric_and_text_object_values_are_distinct(self):
        numeric = self.X.copy()
        text = self.X.copy()
        numeric["category"] = pd.Series(
            [1, 2, 1, 2], index=self.X.index, dtype=object
        )
        text["category"] = pd.Series(
            ["1", "2", "1", "2"], index=self.X.index, dtype=object
        )

        self.assertNotEqual(
            self.fingerprint(numeric), self.fingerprint(text)
        )

    def test_unsupported_scalar_is_rejected(self):
        changed = self.X.copy()
        changed["category"] = pd.Series(
            [[1], [2], [1], [2]], index=self.X.index, dtype=object
        )

        with self.assertRaises(ValueError):
            self.fingerprint(changed)

    def test_misaligned_labels_are_rejected(self):
        changed = self.y.copy()
        changed.index = [20, 21, 22, 23]

        with self.assertRaises(ValueError):
            self.fingerprint(y=changed)


if __name__ == "__main__":
    unittest.main()
