import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from backend.data.csv_ingestion import load_classification_csv


class ClassificationCSVIngestionTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "sample.csv"

    def write(self, content):
        data = content.encode("utf-8") if isinstance(content, str) else content
        self.path.write_bytes(data)
        return data

    def test_labels_and_feature_text_are_preserved(self):
        self.write("code,target\n001,001\n002,002\nNA,001\nnull,002\n")
        result = load_classification_csv(self.path, target_column="target")
        self.assertEqual(result.X["code"].tolist(), ["001", "002", "NA", "null"])
        self.assertEqual(result.y.tolist(), ["001", "002", "001", "002"])
        self.assertNotIn("target", result.X.columns)
        self.assertTrue(result.X.index.equals(result.y.index))
        self.assertEqual(result.provenance["search_eligibility"], "not_assessed")

    def test_only_empty_fields_are_missing(self):
        self.write("feature,target\n,a\nNA,b\nnull,a\ntext,b\n")
        result = load_classification_csv(self.path, target_column="target")
        self.assertTrue(pd.isna(result.X.iloc[0, 0]))
        self.assertEqual(result.X.iloc[1:, 0].tolist(), ["NA", "null", "text"])

    def test_bom_quotes_unicode_and_multiline_fields(self):
        self.write(
            '\ufefffeature,target\r\n"hello,world",الف\r\n'
            '"two\nlines",ب\r\n'
        )
        result = load_classification_csv(self.path, target_column="target")
        self.assertEqual(result.X["feature"].tolist(), ["hello,world", "two\nlines"])
        self.assertEqual(result.y.tolist(), ["الف", "ب"])

    def test_source_hash_and_fingerprint_are_reproducible(self):
        content = self.write("feature,target\none,a\ntwo,b\n")
        first = load_classification_csv(self.path, target_column="target")
        second = load_classification_csv(self.path, target_column="target")
        self.assertEqual(
            first.provenance["source_sha256"],
            hashlib.sha256(content).hexdigest(),
        )
        self.assertEqual(first.provenance["source_bytes"], len(content))
        self.assertEqual(first.provenance, second.provenance)
        self.assertEqual(first.provenance["row_count"], 2)
        self.assertEqual(first.provenance["feature_count"], 1)
        json.dumps(first.provenance, allow_nan=False)

    def test_loading_and_mutation_do_not_change_source_or_future_results(self):
        content = self.write("feature,target\none,a\ntwo,b\n")
        first = load_classification_csv(self.path, target_column="target")
        first.X.iloc[0, 0] = "changed"
        first.y.iloc[0] = "changed"
        first.provenance["parser"]["delimiter"] = ";"
        second = load_classification_csv(self.path, target_column="target")
        self.assertEqual(self.path.read_bytes(), content)
        self.assertEqual(second.X.iloc[0, 0], "one")
        self.assertEqual(second.y.iloc[0], "a")
        self.assertEqual(second.provenance["parser"]["delimiter"], ",")

    def test_invalid_headers_and_missing_target_are_rejected(self):
        for content in (
            "", "feature,target\n", "feature,feature\none,two\n",
            " ,target\none,a\n", "feature,\none,a\n",
            "feature,label\none,a\n", "target\na\nb\n",
        ):
            with self.subTest(content=content):
                self.write(content)
                with self.assertRaises(ValueError):
                    load_classification_csv(self.path, target_column="target")

    def test_ragged_blank_and_malformed_rows_are_rejected(self):
        for content in (
            "feature,target\none,a,extra\ntwo,b\n",
            "feature,target\none\ntwo,b\n",
            "feature,target\none,a\n\ntwo,b\n",
            'feature,target\n"unterminated,a\n',
        ):
            with self.subTest(content=content):
                self.write(content)
                with self.assertRaises(ValueError):
                    load_classification_csv(self.path, target_column="target")

    def test_missing_blank_and_single_class_targets_are_rejected(self):
        for content in (
            "feature,target\none,\ntwo,b\n",
            "feature,target\none,   \ntwo,b\n",
            "feature,target\none,a\ntwo,a\n",
        ):
            with self.subTest(content=content):
                self.write(content)
                with self.assertRaises(ValueError):
                    load_classification_csv(self.path, target_column="target")

    def test_limits_accept_exact_boundaries_and_reject_excess(self):
        content = self.write("feature,target\none,a\ntwo,b\n")
        load_classification_csv(
            self.path, target_column="target",
            max_bytes=len(content), max_rows=2, max_columns=2,
        )
        for limits in (
            {"max_bytes": len(content) - 1},
            {"max_rows": 1},
            {"max_columns": 1},
        ):
            with self.subTest(limits=limits):
                with self.assertRaises(ValueError):
                    load_classification_csv(
                        self.path, target_column="target", **limits
                    )

    def test_invalid_controls_start_no_file_read(self):
        self.write("feature,target\none,a\ntwo,b\n")
        with patch.object(Path, "open") as opened:
            for name in ("max_bytes", "max_rows", "max_columns"):
                for value in (True, 0, -1, 1.5, "2", None):
                    with self.subTest(name=name, value=value):
                        with self.assertRaises(ValueError):
                            load_classification_csv(
                                self.path, target_column="target",
                                **{name: value},
                            )
            for target in ("", " ", None, 1):
                with self.subTest(target=target):
                    with self.assertRaises(ValueError):
                        load_classification_csv(self.path, target_column=target)
        opened.assert_not_called()

    def test_invalid_encoding_and_null_characters_are_rejected(self):
        for content in (b"\xfffeature,target\none,a\n", b"feature,target\nx\x00,a\n"):
            with self.subTest(content=content):
                self.write(content)
                with self.assertRaises(ValueError):
                    load_classification_csv(self.path, target_column="target")

    def test_nonlocal_missing_and_non_csv_sources_are_rejected(self):
        for path in (
            123, self.path, Path(self.directory.name),
            Path(self.directory.name) / "sample.csv.gz",
            "https://example.com/sample.csv",
        ):
            with self.subTest(path=str(path)):
                with self.assertRaises(ValueError):
                    load_classification_csv(path, target_column="target")


if __name__ == "__main__":
    unittest.main()
