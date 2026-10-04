import json
import unittest

from backend.evolution.llm_scheduling import plan_feedback_guidance


class LLMGuidanceSchedulingTests(unittest.TestCase):
    def plan(self, **overrides):
        controls = {
            "generation": 2,
            "max_generations": 10,
            "measured_count": 6,
            "parent_count": 2,
            "remaining_evaluations": 4,
            "remaining_calls": 2,
        }
        controls.update(overrides)
        return plan_feedback_guidance(**controls)

    def test_first_generation_waits_for_actual_measurements(self):
        plan = self.plan(generation=1, measured_count=0)
        self.assertFalse(plan["request_proposals"])
        self.assertEqual(plan["max_proposals"], 0)
        self.assertEqual(plan["evaluation_cap"], 4)
        self.assertEqual(plan["reason"], "waiting_for_measured_feedback")

    def test_two_remaining_fits_allow_one_proposal_and_reserve_one(self):
        plan = self.plan(remaining_evaluations=2)
        self.assertTrue(plan["request_proposals"])
        self.assertEqual(plan["max_proposals"], 1)
        self.assertEqual(plan["evaluation_cap"], 1)
        self.assertEqual(plan["reserved_descendant_evaluations"], 1)

    def test_exhausted_or_insufficient_budgets_request_no_proposals(self):
        for overrides in (
            {"remaining_calls": 0},
            {"remaining_evaluations": 0},
            {"remaining_evaluations": 1},
        ):
            with self.subTest(overrides=overrides):
                plan = self.plan(**overrides)
                self.assertFalse(plan["request_proposals"])
                self.assertEqual(plan["max_proposals"], 0)

    def test_last_generation_allows_direct_proposal_without_reservation(self):
        plan = self.plan(generation=10, remaining_evaluations=1)
        self.assertTrue(plan["request_proposals"])
        self.assertEqual(plan["max_proposals"], 1)
        self.assertEqual(plan["evaluation_cap"], 1)
        self.assertEqual(plan["reserved_descendant_evaluations"], 0)

    def test_call_and_parent_caps_and_unbounded_fit_budget(self):
        self.assertEqual(self.plan(remaining_calls=1)["max_proposals"], 1)
        self.assertEqual(self.plan(parent_count=1)["max_proposals"], 1)
        plan = self.plan(remaining_evaluations=None, remaining_calls=None)
        self.assertEqual(plan["max_proposals"], 2)
        self.assertIsNone(plan["evaluation_cap"])
        self.assertEqual(plan["reserved_descendant_evaluations"], 0)
        json.dumps(plan, allow_nan=False)

    def test_invalid_controls_are_rejected(self):
        for overrides in (
            {"generation": True},
            {"generation": 0},
            {"generation": 11},
            {"max_generations": 0},
            {"measured_count": -1},
            {"parent_count": 0},
            {"remaining_calls": True},
            {"remaining_calls": -1},
            {"remaining_evaluations": 1.5},
            {"remaining_evaluations": -1},
        ):
            with self.subTest(overrides=overrides):
                with self.assertRaises(ValueError):
                    self.plan(**overrides)


if __name__ == "__main__":
    unittest.main()
