import unittest

import pandas as pd

from backend.data.schema.detector import detect_schema


class DatasetSchemaEdgeCaseTests(unittest.TestCase):
    def test_object_numbers_and_booleans_are_recognized(self):
        df = pd.DataFrame({
            "number": pd.Series([1, 2.5, None], dtype=object),
            "flag": pd.Series([True, False, None], dtype=object),
            "text": pd.Series(["one", "two", None], dtype=object),
        })

        report = detect_schema(df)

        self.assertEqual(report["numeric_columns"], ["number"])
        self.assertEqual(report["boolean_columns"], ["flag"])
        self.assertEqual(report["categorical_columns"], ["text"])
        self.assertEqual(report["unsupported_columns"], [])

    def test_mixed_and_nested_values_are_unsupported(self):
        df = pd.DataFrame({
            "mixed": [1, "two"],
            "bool_number": pd.Series([True, 1], dtype=object),
            "lists": [[1], [2]],
            "dicts": [{"a": 1}, {"a": 2}],
        })

        report = detect_schema(df)

        self.assertEqual(
            report["unsupported_columns"],
            ["mixed", "bool_number", "lists", "dicts"],
        )
        self.assertEqual(report["categorical_columns"], [])

    def test_complex_and_timedelta_are_unsupported(self):
        df = pd.DataFrame({
            "complex": [1 + 2j, 3 + 4j],
            "duration": pd.to_timedelta([1, 2], unit="D"),
            "date": pd.to_datetime(["2026-01-01", "2026-01-02"]),
        })

        report = detect_schema(df)

        self.assertEqual(
            report["unsupported_columns"], ["complex", "duration"]
        )
        self.assertEqual(report["datetime_columns"], ["date"])

    def test_nullable_and_categorical_values_are_recognized(self):
        df = pd.DataFrame({
            "number": pd.Series([1, pd.NA, 3], dtype="Int64"),
            "flag": pd.Series([True, pd.NA, False], dtype="boolean"),
            "text": pd.Series(["a", None, "b"], dtype="category"),
        })

        report = detect_schema(df)

        self.assertEqual(report["numeric_columns"], ["number"])
        self.assertEqual(report["boolean_columns"], ["flag"])
        self.assertEqual(report["categorical_columns"], ["text"])

    def test_invalid_column_names_are_rejected(self):
        frames = [
            pd.DataFrame([[1, 2]], columns=["same", "same"]),
            pd.DataFrame({1: [1]}),
            pd.DataFrame({"": [1]}),
        ]

        for df in frames:
            with self.subTest(columns=df.columns.tolist()):
                with self.assertRaises(ValueError):
                    detect_schema(df)

    def test_detection_does_not_modify_input(self):
        df = pd.DataFrame({
            "number": pd.Series([1, None], dtype=object),
            "text": ["a", "b"],
        })
        original = df.copy(deep=True)

        detect_schema(df)

        pd.testing.assert_frame_equal(df, original)


if __name__ == "__main__":
    unittest.main()
