import json
import unittest
from copy import deepcopy
from unittest.mock import Mock

import pandas as pd

from backend.agents.data_scientist import assess_classification_dataset
from backend.agents.data_scientist_reasoning import reason_about_dataset


class DataScientistReasoningTests(unittest.TestCase):
    def setUp(self):
        self.X = pd.DataFrame({"value": range(10, 90, 10)})
        self.y = pd.Series([0, 1] * 4, name="target")
        self.assessment = assess_classification_dataset(
            self.X, self.y, validation_fraction=0.5
        )
        self.reasoning = {
            "schema_version": "1.0",
            "agent": "data_scientist",
            "class_balance": "equal_counts",
            "assessment_status": "eligible_for_search",
            "summary": "The implemented technical checks passed.",
            "observations": [{
                "evidence_id": "target",
                "interpretation": "The two classes have equal row counts.",
            }],
            "suggested_actions": [{
                "action": "consider_model_family",
                "evidence_ids": ["dataset", "feature_selection"],
                "rationale": "Compare supported models under equal budgets.",
            }],
            "limitations": ["Leakage remains uncertified."],
        }

    def client_for(self, reasoning=None):
        client = Mock()
        client.generate.return_value = json.dumps(
            self.reasoning if reasoning is None else reasoning
        )
        return client

    def test_valid_reasoning_uses_schema_and_timeout(self):
        client = self.client_for()
        output = reason_about_dataset(
            client, self.assessment, timeout_seconds=5
        )

        self.assertEqual(output["reasoning"], self.reasoning)
        self.assertEqual(output["evidence"]["dataset"]["row_count"], 8)
        options = client.generate.call_args.kwargs
        self.assertEqual(options["timeout_seconds"], 5)
        self.assertEqual(
            options["schema"]["properties"]["assessment_status"],
            {"const": "eligible_for_search"},
        )

    def test_blocked_assessment_cannot_be_overridden(self):
        assessment = assess_classification_dataset(
            self.X.assign(copy=self.y),
            self.y,
            validation_fraction=0.5,
        )

        with self.assertRaises(ValueError):
            reason_about_dataset(self.client_for(), assessment)

        reasoning = deepcopy(self.reasoning)
        reasoning["assessment_status"] = "blocked"
        output = reason_about_dataset(self.client_for(reasoning), assessment)
        self.assertEqual(output["assessment_status"], "blocked")

    def test_unknown_observation_and_action_references_are_rejected(self):
        for location in ("observation", "action"):
            reasoning = deepcopy(self.reasoning)
            if location == "observation":
                reasoning["observations"][0]["evidence_id"] = "invented"
            else:
                reasoning["suggested_actions"][0]["evidence_ids"] = ["invented"]
            with self.subTest(location=location):
                with self.assertRaises(ValueError):
                    reason_about_dataset(
                        self.client_for(reasoning), self.assessment
                    )

    def test_invalid_json_nonfinite_and_extra_fields_are_rejected(self):
        extra = deepcopy(self.reasoning)
        extra["execute_code"] = "print('unexpected')"
        nonfinite = deepcopy(self.reasoning)
        nonfinite["summary"] = float("nan")

        for response in (
            "not JSON", "[]", "null",
            json.dumps(extra), json.dumps(nonfinite),
        ):
            client = Mock()
            client.generate.return_value = response
            with self.subTest(response=response):
                with self.assertRaises(ValueError):
                    reason_about_dataset(client, self.assessment)

    def test_unsupported_action_is_rejected(self):
        reasoning = deepcopy(self.reasoning)
        reasoning["suggested_actions"][0]["action"] = "override_blocker"

        with self.assertRaises(ValueError):
            reason_about_dataset(
                self.client_for(reasoning), self.assessment
            )

    def test_invalid_configuration_does_not_call_client(self):
        client = self.client_for()
        for objective in ("", " ", None, "x" * 4001):
            with self.subTest(objective=objective):
                with self.assertRaises(ValueError):
                    reason_about_dataset(
                        client, self.assessment, objective=objective
                    )
        for timeout in (True, 0, -1, float("nan"), float("inf"), "5"):
            with self.subTest(timeout=timeout):
                with self.assertRaises(ValueError):
                    reason_about_dataset(
                        client, self.assessment, timeout_seconds=timeout
                    )
        client.generate.assert_not_called()

    def test_no_timeout_override_preserves_client_default(self):
        client = self.client_for()
        reason_about_dataset(client, self.assessment)

        self.assertNotIn("timeout_seconds", client.generate.call_args.kwargs)

    def test_returned_data_does_not_share_assessment_state(self):
        original = deepcopy(self.assessment)
        output = reason_about_dataset(self.client_for(), self.assessment)
        output["evidence"]["dataset"]["row_count"] = 999
        output["reasoning"]["summary"] = "Changed"

        self.assertEqual(self.assessment, original)

    def test_client_failure_is_visible(self):
        client = Mock()
        client.generate.side_effect = RuntimeError("Client unavailable")

        with self.assertRaisesRegex(RuntimeError, "Client unavailable"):
            reason_about_dataset(client, self.assessment)


    def test_incorrect_structured_class_balance_is_rejected(self):
        reasoning = deepcopy(self.reasoning)
        reasoning["class_balance"] = "unequal_counts"

        with self.assertRaises(ValueError):
            reason_about_dataset(
                self.client_for(reasoning), self.assessment
            )


if __name__ == "__main__":
    unittest.main()
