import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from backend.agents.data_scientist import assess_classification_dataset
from backend.data.csv_preparation import prepare_classification_csv


class CSVPreparationTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "sample.csv"
        rows = [
            f"{index},{'north' if index % 3 else 'south'},{index % 2}"
            for index in range(40)
        ]
        self.path.write_text(
            "amount,region,target\n" + "\n".join(rows) + "\n",
            encoding="utf-8",
        )

    def prepare(self, **options):
        settings = {
            "target_column": "target",
            "numeric_columns": ["amount"],
        }
        settings.update(options)
        return prepare_classification_csv(self.path, **settings)

    def test_assessment_receives_only_development_rows(self):
        with patch(
            "backend.data.csv_preparation.assess_classification_dataset",
            wraps=assess_classification_dataset,
        ) as assessor:
            result = self.prepare()

        X, y = assessor.call_args.args
        pd.testing.assert_frame_equal(X, result.X_development)
        pd.testing.assert_series_equal(y, result.y_development)
        self.assertTrue(set(X.index).isdisjoint(result.X_test.index))
        self.assertEqual(len(X), 32)
        self.assertEqual(len(result.X_test), 8)
        self.assertEqual(result.assessment["profile"]["row_count"], 32)
        self.assertEqual(
            result.provenance["partition"]["assessment_scope"],
            "development_only",
        )
        self.assertFalse(
            result.provenance["partition"]["test_used_for_search"]
        )

    def test_partitions_cover_source_and_preserve_labels(self):
        result = self.prepare()
        self.assertEqual(
            set(result.X_development.index) | set(result.X_test.index),
            set(range(40)),
        )
        self.assertTrue(
            result.X_development.index.equals(result.y_development.index)
        )
        self.assertTrue(result.X_test.index.equals(result.y_test.index))
        for labels in (result.y_development, result.y_test):
            self.assertEqual(set(labels), {"0", "1"})
        self.assertNotIn("target", result.X_development.columns)
        self.assertEqual(result.provenance["leakage_assessment"], "not_certified")
        json.dumps(result.provenance, allow_nan=False)
        json.dumps(result.assessment, allow_nan=False)

    def test_preparation_is_reproducible_and_outputs_are_independent(self):
        first = self.prepare()
        second = self.prepare()
        pd.testing.assert_frame_equal(first.X_development, second.X_development)
        pd.testing.assert_frame_equal(first.X_test, second.X_test)
        self.assertEqual(first.provenance, second.provenance)

        first.X_development.iloc[0, 0] = 999
        first.provenance["partition"]["development_rows"] = -1
        first.assessment["status"] = "changed"
        third = self.prepare()
        pd.testing.assert_frame_equal(second.X_development, third.X_development)
        self.assertEqual(second.provenance, third.provenance)
        self.assertEqual(second.assessment, third.assessment)

    def test_changed_test_seed_changes_reserved_partition(self):
        first = self.prepare(test_seed=42)
        second = self.prepare(test_seed=23)
        self.assertNotEqual(set(first.X_test.index), set(second.X_test.index))
        self.assertNotEqual(
            first.provenance["partition"]["reserved_test_fingerprint"],
            second.provenance["partition"]["reserved_test_fingerprint"],
        )

    def test_target_copy_still_blocks_development_assessment(self):
        rows = [f"{index},{index % 2},{index % 2}" for index in range(40)]
        self.path.write_text(
            "amount,copy,target\n" + "\n".join(rows) + "\n",
            encoding="utf-8",
        )
        result = self.prepare()
        self.assertEqual(result.assessment["status"], "blocked")
        self.assertEqual(result.provenance["search_eligibility"], "blocked")
        self.assertIn(
            "exact_target_copy",
            {item["rule"] for item in result.assessment["blockers"]},
        )

    def test_unique_text_identifiers_require_review(self):
        rows = [f"{index},id_{index},{index % 2}" for index in range(40)]
        self.path.write_text(
            "amount,identifier,target\n" + "\n".join(rows) + "\n",
            encoding="utf-8",
        )
        result = self.prepare()
        self.assertEqual(result.assessment["status"], "review_required")
        self.assertEqual(
            result.provenance["search_eligibility"], "review_required"
        )

    def test_invalid_outer_split_starts_no_assessment(self):
        for options in (
            {"test_fraction": 0}, {"test_fraction": 1},
            {"test_fraction": float("nan")}, {"test_seed": True},
        ):
            with self.subTest(options=options):
                with patch(
                    "backend.data.csv_preparation.assess_classification_dataset"
                ) as assessor:
                    with self.assertRaises(ValueError):
                        self.prepare(**options)
                assessor.assert_not_called()

    def test_infeasible_class_counts_start_no_assessment(self):
        self.path.write_text(
            "amount,target\n1,a\n2,a\n3,a\n4,b\n",
            encoding="utf-8",
        )
        with patch(
            "backend.data.csv_preparation.assess_classification_dataset"
        ) as assessor:
            with self.assertRaises(ValueError):
                self.prepare()
        assessor.assert_not_called()


if __name__ == "__main__":
    unittest.main()
