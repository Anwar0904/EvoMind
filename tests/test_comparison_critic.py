import json
import unittest
from copy import deepcopy
from unittest.mock import patch

import test_comparison_records as record_tests

from backend.agents.critic import (
    critique_comparison_record,
    validate_comparison_critique,
)


class ComparisonCriticTests(unittest.TestCase):
    def setUp(self):
        fixture = record_tests.ComparisonRecordTests(
            "test_record_reads_back_from_new_store_and_verifies"
        )
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.record = deepcopy(fixture.record)

    def changed_scores(self, baseline_score, candidate_score):
        record = deepcopy(self.record)
        comparison = record["result"]["comparisons"][0]
        comparison["baseline"]["metrics"]["f1_macro"] = baseline_score
        comparison["candidate"]["metrics"]["f1_macro"] = candidate_score
        comparison["f1_macro_delta"] = candidate_score - baseline_score
        return record

    def test_equal_scores_have_no_material_difference(self):
        review = critique_comparison_record(self.record)
        validate_comparison_critique(review, self.record)
        self.assertTrue(review["review_required"])
        self.assertFalse(review["promotion_allowed"])
        self.assertEqual(review["generalization_assessment"], "not_established")
        self.assertEqual(review["leakage_assessment"], "not_certified")
        for item in review["reviews"]:
            self.assertEqual(item["outcome"], "no_material_difference")

    def test_candidate_improvement_is_limited_to_holdout(self):
        record = self.changed_scores(0.5, 0.75)
        review = critique_comparison_record(record)
        self.assertEqual(
            review["reviews"][0]["outcome"], "candidate_better_on_holdout"
        )
        self.assertEqual(review["reviews"][0]["f1_macro_delta"], 0.25)
        self.assertFalse(review["promotion_allowed"])
        validate_comparison_critique(review, record)

    def test_baseline_improvement_is_limited_to_holdout(self):
        record = self.changed_scores(0.75, 0.5)
        review = critique_comparison_record(record)
        self.assertEqual(
            review["reviews"][0]["outcome"], "baseline_better_on_holdout"
        )
        validate_comparison_critique(review, record)

    def test_exact_positive_and_negative_thresholds_are_not_exceeded(self):
        for baseline, candidate in [(0.5, 0.75), (0.75, 0.5)]:
            record = self.changed_scores(baseline, candidate)
            review = critique_comparison_record(
                record, minimum_absolute_delta=0.25
            )
            self.assertEqual(
                review["reviews"][0]["outcome"], "no_material_difference"
            )

    def test_zero_threshold_distinguishes_nonzero_difference(self):
        record = self.changed_scores(0.5, 0.75)
        review = critique_comparison_record(
            record, minimum_absolute_delta=0
        )
        self.assertEqual(
            review["reviews"][0]["outcome"], "candidate_better_on_holdout"
        )
        self.assertEqual(
            review["reviews"][1]["outcome"], "no_material_difference"
        )

    def test_nonconvergence_overrides_positive_delta(self):
        record = self.changed_scores(0.5, 0.75)
        comparison = record["result"]["comparisons"][0]
        comparison["baseline"]["converged"] = False
        comparison["baseline"]["warnings"] = [{
            "category": "ConvergenceWarning",
            "message": "Iteration limit reached.",
        }]
        comparison["status"] = "not_converged"

        review = critique_comparison_record(record)
        self.assertEqual(
            review["reviews"][0]["outcome"], "inconclusive_nonconvergence"
        )
        self.assertEqual(review["reviews"][0]["f1_macro_delta"], 0.25)
        validate_comparison_critique(review, record)

    def test_failed_evaluation_is_inconclusive_with_null_delta(self):
        record = deepcopy(self.record)
        comparison = record["result"]["comparisons"][0]
        comparison["baseline"] = {
            "status": "failed",
            "metrics": None,
            "converged": None,
            "warnings": [],
            "error": {
                "code": "TIMEOUT_EXCEEDED",
                "exception_type": "TimeoutError",
            },
            "duration_seconds": 0.1,
        }
        comparison["status"] = "incomplete"
        comparison["f1_macro_delta"] = None
        record["result"]["completed_evaluations"] = 5
        record["result"]["failed_evaluations"] = 1

        review = critique_comparison_record(record)
        item = review["reviews"][0]
        self.assertEqual(item["outcome"], "inconclusive_failure")
        self.assertIsNone(item["baseline_f1_macro"])
        self.assertIsNone(item["f1_macro_delta"])
        validate_comparison_critique(review, record)

    def test_invalid_thresholds_are_rejected(self):
        for threshold in [
            True, -0.1, 1.1, float("nan"), float("inf"), "0.01",
        ]:
            with self.subTest(threshold=threshold):
                with self.assertRaises(ValueError):
                    critique_comparison_record(
                        self.record, minimum_absolute_delta=threshold
                    )

    def test_malformed_source_record_is_rejected(self):
        changed = deepcopy(self.record)
        changed["result"]["comparisons"][0]["f1_macro_delta"] = 0.5
        with self.assertRaises(ValueError):
            critique_comparison_record(changed)

    def test_changed_source_content_invalidates_review(self):
        review = critique_comparison_record(self.record)
        changed = deepcopy(self.record)
        changed["dataset_version_id"] = "another-version"
        with self.assertRaisesRegex(ValueError, "source"):
            validate_comparison_critique(review, changed)

    def test_altered_classifications_metrics_flags_and_hash_are_rejected(self):
        original = critique_comparison_record(self.record)
        changes = [
            lambda r: r["reviews"][0].update(
                outcome="candidate_better_on_holdout"
            ),
            lambda r: r["reviews"][0].update(candidate_f1_macro=0.99),
            lambda r: r["source_comparison"].update(sha256="0" * 64),
            lambda r: r.update(promotion_allowed=True),
            lambda r: r.update(review_required=False),
            lambda r: r["limitations"].clear(),
            lambda r: r["reviews"].reverse(),
        ]
        for change in changes:
            changed = deepcopy(original)
            change(changed)
            with self.assertRaises(ValueError):
                validate_comparison_critique(changed, self.record)

    def test_inputs_and_future_reviews_are_independent(self):
        original = deepcopy(self.record)
        review = critique_comparison_record(self.record)
        review["reviews"][0]["reason"] = "Changed"
        review["limitations"].clear()
        fresh = critique_comparison_record(self.record)
        self.assertEqual(self.record, original)
        self.assertNotEqual(fresh["reviews"][0]["reason"], "Changed")
        self.assertTrue(fresh["limitations"])

    def test_review_is_finite_json_and_starts_no_training(self):
        with patch(
            "sklearn.pipeline.Pipeline.fit",
            side_effect=AssertionError("Critic attempted model fitting"),
        ) as fit:
            review = critique_comparison_record(self.record)
            validate_comparison_critique(review, self.record)
        fit.assert_not_called()
        self.assertEqual(
            json.loads(json.dumps(review, allow_nan=False)), review
        )


if __name__ == "__main__":
    unittest.main()
