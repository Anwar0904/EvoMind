import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import pandas as pd

from backend.data.csv_ingestion import (
    convert_csv_numeric_features,
    load_classification_csv,
)


class CSVNumericConversionTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "sample.csv"

    def load(self, content):
        self.path.write_text(content, encoding="utf-8")
        return load_classification_csv(self.path, target_column="target")

    def test_explicit_conversion_preserves_labels_missingness_and_other_text(self):
        loaded = self.load(
            "amount,code,target\n1.5,001,001\n,002,002\n3,NA,001\n4,null,002\n"
        )
        result = convert_csv_numeric_features(
            loaded, numeric_columns=["amount"]
        )
        self.assertEqual(result.X["amount"].dropna().tolist(), [1.5, 3.0, 4.0])
        self.assertTrue(pd.isna(result.X["amount"].iloc[1]))
        self.assertEqual(result.X["code"].tolist(), ["001", "002", "NA", "null"])
        pd.testing.assert_series_equal(result.y, loaded.y)
        self.assertEqual(
            result.provenance["ingested_data_fingerprint"],
            loaded.provenance["data_fingerprint"],
        )
        self.assertNotEqual(
            result.provenance["data_fingerprint"],
            loaded.provenance["data_fingerprint"],
        )
        self.assertEqual(
            result.provenance["source_sha256"],
            loaded.provenance["source_sha256"],
        )
        self.assertEqual(result.provenance["search_eligibility"], "not_assessed")
        json.dumps(result.provenance, allow_nan=False)

    def test_inputs_and_output_snapshots_are_independent(self):
        loaded = self.load("amount,city,target\n1,a,x\n2,b,y\n")
        original_X = loaded.X.copy(deep=True)
        original_y = loaded.y.copy(deep=True)
        original_provenance = deepcopy(loaded.provenance)
        selection = ["amount"]

        result = convert_csv_numeric_features(
            loaded, numeric_columns=selection
        )
        result.X.iloc[0, 0] = 999
        result.y.iloc[0] = "changed"
        result.provenance["parser"]["delimiter"] = ";"
        selection.append("city")

        pd.testing.assert_frame_equal(loaded.X, original_X)
        pd.testing.assert_series_equal(loaded.y, original_y)
        self.assertEqual(loaded.provenance, original_provenance)
        self.assertEqual(
            result.provenance["numeric_conversion"]["numeric_columns"],
            ["amount"],
        )

    def test_invalid_numeric_text_is_rejected_without_changing_input(self):
        for value in ("bad", "NA", "null", "inf", "-inf", "1e999", " "):
            with self.subTest(value=value):
                loaded = self.load(f"amount,target\n1,a\n{value},b\n")
                original = loaded.X.copy(deep=True)
                with self.assertRaises(ValueError):
                    convert_csv_numeric_features(
                        loaded, numeric_columns=["amount"]
                    )
                pd.testing.assert_frame_equal(loaded.X, original)

    def test_invalid_selections_are_rejected(self):
        loaded = self.load("amount,target\n1,a\n2,b\n")
        for selection in (
            None, "amount", ("amount",), [1], [""],
            ["amount", "amount"], ["missing"], ["target"],
        ):
            with self.subTest(selection=selection):
                with self.assertRaises(ValueError):
                    convert_csv_numeric_features(
                        loaded, numeric_columns=selection
                    )

    def test_modified_data_is_rejected_by_fingerprint(self):
        for field in ("X", "y"):
            loaded = self.load("amount,target\n1,a\n2,b\n")
            getattr(loaded, field).iloc[0] = "changed"
            with self.subTest(field=field):
                with self.assertRaisesRegex(ValueError, "fingerprint"):
                    convert_csv_numeric_features(
                        loaded, numeric_columns=["amount"]
                    )

    def test_exact_target_copy_is_rejected_before_numeric_conversion(self):
        loaded = self.load("copy,target\n001,001\n002,002\n")
        with self.assertRaisesRegex(ValueError, "target-copy"):
            convert_csv_numeric_features(loaded, numeric_columns=["copy"])

    def test_all_missing_features_are_rejected(self):
        loaded = self.load("amount,target\n,a\n,b\n")
        for selection in ([], ["amount"]):
            with self.subTest(selection=selection):
                with self.assertRaises(ValueError):
                    convert_csv_numeric_features(
                        loaded, numeric_columns=selection
                    )

    def test_text_only_selection_preserves_values(self):
        loaded = self.load("city,target\nPeshawar,a\nLahore,b\n")
        result = convert_csv_numeric_features(loaded, numeric_columns=[])
        pd.testing.assert_frame_equal(result.X, loaded.X)
        pd.testing.assert_series_equal(result.y, loaded.y)
        self.assertEqual(
            result.provenance["numeric_conversion"]["categorical_columns"],
            ["city"],
        )

    def test_repeat_conversion_and_wrong_input_are_rejected(self):
        loaded = self.load("amount,target\n1,a\n2,b\n")
        result = convert_csv_numeric_features(
            loaded, numeric_columns=["amount"]
        )
        with self.assertRaisesRegex(ValueError, "already"):
            convert_csv_numeric_features(result, numeric_columns=["amount"])
        with self.assertRaises(ValueError):
            convert_csv_numeric_features({}, numeric_columns=[])


if __name__ == "__main__":
    unittest.main()
