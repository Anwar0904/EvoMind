import unittest

import pandas as pd

from backend.data.schema.detector import detect_schema


class DatasetSchemaTests(unittest.TestCase):

    def test_detects_basic_column_types(self):
        df = pd.DataFrame({
            "age": [20, 30, 40],
            "salary": [50000, 70000, 90000],
            "city": ["Peshawar", "Lahore", "Islamabad"],
            "active": [True, False, True],
        })

        result = detect_schema(df)

        self.assertEqual(
            result["numeric_columns"],
            ["age", "salary"],
        )
        self.assertEqual(
            result["categorical_columns"],
            ["city"],
        )
        self.assertEqual(
            result["boolean_columns"],
            ["active"],
        )
        self.assertEqual(
            result["datetime_columns"],
            [],
        )

    def test_empty_dataset_is_rejected(self):
        with self.assertRaises(ValueError):
            detect_schema(pd.DataFrame())

    def test_non_dataframe_is_rejected(self):
        with self.assertRaises(TypeError):
            detect_schema([1, 2, 3])


if __name__ == "__main__":
    unittest.main()
