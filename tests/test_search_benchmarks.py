import unittest
from unittest.mock import patch

import pandas as pd
import scripts.benchmark_search_baselines as benchmark


class SearchBenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.X = pd.DataFrame({"value": [1, 1, 2, 3]})
        self.y = pd.Series([0, 0, 1, 1], name="target")

    def test_unique_variant_records_removed_rows_and_preserves_alignment(self):
        X, y, metadata = benchmark.prepare_dataset(
            self.X, self.y, "unique_features"
        )
        self.assertEqual(metadata["original_rows"], 4)
        self.assertEqual(metadata["retained_rows"], 3)
        self.assertEqual(metadata["removed_feature_duplicates"], 1)
        self.assertTrue(X.index.equals(y.index))
        self.assertFalse(X.duplicated().any())
        self.assertEqual(list(X.index), [0, 2, 3])

    def test_conflicting_duplicate_labels_are_rejected(self):
        self.y.iloc[1] = 1
        with self.assertRaisesRegex(ValueError, "conflicting"):
            benchmark.prepare_dataset(self.X, self.y, "unique_features")

    def test_default_policy_preserves_rows_for_assessment_review(self):
        X, y, metadata = benchmark.prepare_dataset(
            self.X, self.y, "reject"
        )
        pd.testing.assert_frame_equal(X, self.X)
        pd.testing.assert_series_equal(y, self.y)
        self.assertEqual(metadata["removed_feature_duplicates"], 0)

    def test_preparation_returns_independent_copies(self):
        X, y, _ = benchmark.prepare_dataset(
            self.X, self.y, "unique_features"
        )
        X.iloc[0, 0] = 999
        y.iloc[0] = 99
        self.assertEqual(self.X.iloc[0, 0], 1)
        self.assertEqual(self.y.iloc[0], 0)

    def test_invalid_policy_and_index_mismatch_are_rejected(self):
        with self.assertRaises(ValueError):
            benchmark.prepare_dataset(self.X, self.y, "silent_override")
        shifted = self.y.copy()
        shifted.index = [4, 5, 6, 7]
        with self.assertRaises(ValueError):
            benchmark.prepare_dataset(self.X, shifted, "unique_features")

    def test_summary_uses_paired_runs_and_keeps_dataset_results_separate(self):
        cases = [
            {"dataset": "a", "random_best_f1_macro": 0.5,
             "evolutionary_best_f1_macro": 0.75},
            {"dataset": "a", "random_best_f1_macro": 0.75,
             "evolutionary_best_f1_macro": 0.5},
            {"dataset": "a", "random_best_f1_macro": None,
             "evolutionary_best_f1_macro": 1.0},
            {"dataset": "b", "random_best_f1_macro": 0.8,
             "evolutionary_best_f1_macro": 0.8},
        ]
        first, second = benchmark.summarize(cases)
        self.assertEqual(first["paired_runs"], 2)
        self.assertEqual(first["excluded_runs"], 1)
        self.assertEqual(first["mean_evolutionary_minus_random"], 0)
        self.assertAlmostEqual(first["sample_std_delta"], 0.3535533905932738)
        self.assertEqual(first["evolutionary_wins"], 1)
        self.assertEqual(first["random_wins"], 1)
        self.assertEqual(second["ties"], 1)
        self.assertIsNone(second["sample_std_delta"])

    def test_no_usable_pairs_produce_null_statistics(self):
        result = benchmark.summarize([
            {"dataset": "a", "random_best_f1_macro": None,
             "evolutionary_best_f1_macro": None}
        ])[0]
        self.assertEqual(result["paired_runs"], 0)
        self.assertEqual(result["excluded_runs"], 1)
        self.assertIsNone(result["mean_evolutionary_minus_random"])
        self.assertIsNone(result["random_mean_best_f1_macro"])

    def test_insufficient_whole_budget_starts_no_search(self):
        arguments = [
            "benchmark", "--datasets", "iris", "--seeds", "17", "23",
            "--max-evaluations", "4", "--total-max-evaluations", "15",
        ]
        with patch("sys.argv", arguments):
            with patch.object(benchmark, "run_random_search") as search:
                with self.assertRaises(SystemExit):
                    benchmark.main()
        search.assert_not_called()

    def test_unmodified_iris_review_starts_no_search(self):
        arguments = [
            "benchmark", "--datasets", "iris", "--seeds", "17", "23",
            "--max-evaluations", "4", "--total-max-evaluations", "16",
        ]
        with patch("sys.argv", arguments):
            with patch.object(benchmark, "run_random_search") as search:
                with self.assertRaisesRegex(ValueError, "assessment requires review"):
                    benchmark.main()
        search.assert_not_called()


if __name__ == "__main__":
    unittest.main()
