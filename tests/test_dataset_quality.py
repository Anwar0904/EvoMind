import json
import unittest

import numpy as np
import pandas as pd

from backend.data.quality.checks import analyze_quality


class DatasetQualityTests(unittest.TestCase):
    def test_reports_missing_duplicates_and_constant_columns(self):
        df = pd.DataFrame({
            "age": [20, 20, None, 40],
            "city": ["Lahore", "Lahore", "Peshawar", "Islamabad"],
            "country": ["Pakistan"] * 4,
            "empty": [None] * 4,
        })
        result = analyze_quality(df)

        self.assertEqual(
            result["missing_values"]["age"],
            {"count": 1, "percentage": 25.0},
        )
        self.assertEqual(result["duplicate_rows"], 1)
        self.assertEqual(result["constant_columns"], ["country"])
        self.assertEqual(result["all_missing_columns"], ["empty"])
        json.dumps(result, allow_nan=False)

    def test_missing_representations_and_nullable_columns(self):
        df = pd.DataFrame({
            "mixed": pd.Series([None, np.nan, pd.NA, "text"], dtype=object),
            "number": pd.Series([1, pd.NA, 2, 3], dtype="Int64"),
            "flag": pd.Series([True, pd.NA, False, True], dtype="boolean"),
        })
        result = analyze_quality(df)

        self.assertEqual(result["missing_values"]["mixed"]["count"], 3)
        self.assertEqual(result["missing_values"]["number"]["count"], 1)
        self.assertEqual(result["missing_values"]["flag"]["count"], 1)

    def test_constant_column_can_contain_missing_values(self):
        result = analyze_quality(pd.DataFrame({
            "constant": ["same", None, "same"],
            "empty": [None, None, None],
        }))
        self.assertEqual(result["constant_columns"], ["constant"])
        self.assertEqual(result["all_missing_columns"], ["empty"])

    def test_duplicates_count_extra_occurrences_and_ignore_index(self):
        df = pd.DataFrame({"value": [7, 7, 7]}, index=[10, 20, 30])
        self.assertEqual(analyze_quality(df)["duplicate_rows"], 2)

    def test_input_is_not_modified(self):
        df = pd.DataFrame({"value": [1, None, 1]})
        original = df.copy(deep=True)
        analyze_quality(df)
        pd.testing.assert_frame_equal(df, original)

    def test_invalid_inputs_are_rejected(self):
        with self.assertRaises(TypeError):
            analyze_quality([1, 2])

        invalid_frames = [
            pd.DataFrame(),
            pd.DataFrame(columns=["value"]),
            pd.DataFrame([[1, 2]], columns=["same", "same"]),
            pd.DataFrame({0: [1]}),
            pd.DataFrame({"": [1]}),
        ]
        for df in invalid_frames:
            with self.subTest(columns=df.columns.tolist()):
                with self.assertRaises(ValueError):
                    analyze_quality(df)


if __name__ == "__main__":
    unittest.main()
