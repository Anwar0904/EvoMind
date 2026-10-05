import json
import unittest

import pandas as pd

from backend.data.profiling.profile import profile_dataset


class DatasetProfileTests(unittest.TestCase):
    def test_combines_schema_quality_and_column_counts(self):
        df = pd.DataFrame({
            "age": [20, 30, None, 40],
            "city": ["Lahore", "Lahore", "Peshawar", "Islamabad"],
            "active": pd.Series([True, False, pd.NA, True], dtype="boolean"),
        })
        result = profile_dataset(df)

        self.assertEqual(result["schema_version"], "1.0")
        self.assertEqual(result["row_count"], 4)
        self.assertEqual(result["column_count"], 3)
        self.assertEqual(result["schema"]["numeric_columns"], ["age"])
        self.assertEqual(result["schema"]["categorical_columns"], ["city"])
        self.assertEqual(result["schema"]["boolean_columns"], ["active"])
        self.assertEqual(
            result["quality"]["missing_values"]["age"],
            {"count": 1, "percentage": 25.0},
        )
        columns = {item["name"]: item for item in result["columns"]}
        self.assertEqual(columns["age"]["observed_count"], 3)
        self.assertEqual(columns["city"]["unique_observed_count"], 3)
        self.assertEqual(columns["active"]["unique_observed_count"], 2)

    def test_datetime_nullable_and_empty_columns_are_reported(self):
        df = pd.DataFrame({
            "date": pd.to_datetime(["2026-01-01", None, "2026-01-03"]),
            "number": pd.Series([1, pd.NA, 2], dtype="Int64"),
            "empty": [None, None, None],
        })
        result = profile_dataset(df)

        self.assertEqual(result["schema"]["datetime_columns"], ["date"])
        self.assertEqual(result["schema"]["numeric_columns"], ["number"])
        self.assertEqual(result["quality"]["all_missing_columns"], ["empty"])
        columns = {item["name"]: item for item in result["columns"]}
        self.assertEqual(columns["date"]["observed_count"], 2)
        self.assertEqual(columns["empty"]["unique_observed_count"], 0)
        json.dumps(result, allow_nan=False)

    def test_input_and_returned_reports_are_independent(self):
        df = pd.DataFrame({"value": [1, None, 2]})
        original = df.copy(deep=True)
        result = profile_dataset(df)
        result["schema"]["numeric_columns"].clear()

        pd.testing.assert_frame_equal(df, original)
        self.assertEqual(
            profile_dataset(df)["schema"]["numeric_columns"], ["value"]
        )

    def test_report_survives_json_round_trip(self):
        result = profile_dataset(pd.DataFrame({
            "category": pd.Categorical(["a", "b", None]),
            "value": [1.0, 2.0, None],
        }))
        self.assertEqual(
            json.loads(json.dumps(result, allow_nan=False)), result
        )

    def test_invalid_input_is_rejected(self):
        with self.assertRaises(TypeError):
            profile_dataset([1, 2])
        for df in (
            pd.DataFrame(),
            pd.DataFrame([[1, 2]], columns=["same", "same"]),
        ):
            with self.subTest(columns=df.columns.tolist()):
                with self.assertRaises(ValueError):
                    profile_dataset(df)


if __name__ == "__main__":
    unittest.main()
