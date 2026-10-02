import json
import unittest

import numpy as np
import pandas as pd

from backend.data.profiling.target import analyze_class_distribution


class TargetDistributionTests(unittest.TestCase):
    def setUp(self):
        self.X = pd.DataFrame({"value": [10, 20, 30, 40]})

    def test_imbalanced_binary_distribution(self):
        y = pd.Series(["normal", "normal", "normal", "fraud"], name="target")
        result = analyze_class_distribution(self.X, y)
        counts = {item["label"]: item["count"] for item in result["classes"]}

        self.assertEqual(counts, {"normal": 3, "fraud": 1})
        self.assertEqual(result["largest_to_smallest_ratio"], 3.0)
        self.assertEqual(result["smallest_class_fraction"], 0.25)
        self.assertEqual(result["target_type"], "binary")

    def test_balanced_boolean_labels_remain_booleans(self):
        y = pd.Series([True, False, True, False], name="target")
        result = analyze_class_distribution(self.X, y)

        self.assertEqual(result["largest_to_smallest_ratio"], 1.0)
        self.assertTrue(all(
            type(item["label"]) is bool for item in result["classes"]
        ))
        self.assertEqual(
            json.loads(json.dumps(result, allow_nan=False)), result
        )

    def test_multiclass_numeric_labels_are_json_compatible(self):
        y = pd.Series(np.array([0, 1, 2, 2], dtype=np.int64), name="target")
        result = analyze_class_distribution(self.X, y)

        self.assertEqual(result["target_type"], "multiclass")
        self.assertEqual(result["class_count"], 3)
        self.assertEqual(result["largest_to_smallest_ratio"], 2.0)
        self.assertEqual(sum(item["count"] for item in result["classes"]), 4)
        self.assertAlmostEqual(
            sum(item["percentage"] for item in result["classes"]), 100.0
        )
        json.dumps(result, allow_nan=False)

    def test_unused_categorical_labels_do_not_count_as_classes(self):
        y = pd.Series(
            pd.Categorical(["a", "b", "a", "b"], categories=["a", "b", "unused"]),
            name="target",
        )
        result = analyze_class_distribution(self.X, y)

        self.assertEqual(result["class_count"], 2)
        self.assertEqual(result["smallest_class_count"], 2)

    def test_invalid_targets_are_rejected(self):
        targets = [
            [0, 1, 0, 1],
            pd.Series([0, 1, None, 1]),
            pd.Series([0, 0, 0, 0]),
            pd.Series([0.1, 0.2, 0.3, 0.4]),
            pd.Series([0, 1, np.inf, 1]),
            pd.Series(["a", 1, "a", 1], dtype=object),
            pd.Series([0, 1]),
            pd.Series([0, 1, 0, 1], index=[3, 2, 1, 0]),
        ]
        for y in targets:
            with self.subTest(target=repr(y)):
                with self.assertRaises(ValueError):
                    analyze_class_distribution(self.X, y)

    def test_target_in_features_is_rejected(self):
        y = pd.Series([0, 1, 0, 1], name="target")
        X = self.X.assign(target=y)

        with self.assertRaises(ValueError):
            analyze_class_distribution(X, y)

    def test_inputs_are_not_modified(self):
        y = pd.Series([0, 1, 0, 1], name="target")
        original_X = self.X.copy(deep=True)
        original_y = y.copy(deep=True)

        analyze_class_distribution(self.X, y)

        pd.testing.assert_frame_equal(self.X, original_X)
        pd.testing.assert_series_equal(y, original_y)


if __name__ == "__main__":
    unittest.main()
