import json
import unittest
from copy import deepcopy
from unittest.mock import Mock

import pandas as pd

from backend.agents.data_scientist import assess_classification_dataset
from backend.agents.research import (
    propose_research_hypotheses,
    validate_research_hypotheses,
)


class ResearchAgentTests(unittest.TestCase):
    def setUp(self):
        self.X = pd.DataFrame({
            "value": [1, 3, 2, 4, 5, 7, 6, 8],
        })
        self.y = pd.Series([0, 1, 0, 1, 0, 1, 0, 1], name="target")
        self.assessment = assess_classification_dataset(
            self.X, self.y, validation_fraction=0.5
        )
        self.report = {
            "schema_version": "1.0",
            "agent": "research",
            "assessment_status": self.assessment["status"],
            "objective": "Improve validation macro F1",
            "hypotheses": [{
                "hypothesis_id": "H1",
                "statement": 'Changing logistic regression numeric scaling from none to standard may change validation macro F1 while other settings remain fixed.',
                "comparison": "standard_scaling_vs_no_scaling",
                "evidence_ids": ["column/0"],
                "rationale": "Test the numeric feature with other settings fixed.",
            }],
            "limitations": [
                "This is an untested hypothesis on a small development dataset."
            ],
        }

    def client(self, report=None):
        proposal = deepcopy(self.report if report is None else report)
        for hypothesis in proposal["hypotheses"]:
            hypothesis.pop("statement", None)
        return Mock(generate=Mock(return_value=json.dumps(proposal)))

    def test_valid_proposal_passes_schema_and_timeout(self):
        client = self.client()
        output = propose_research_hypotheses(
            client, self.assessment, timeout_seconds=30
        )
        self.assertEqual(output["research"], self.report)
        self.assertTrue(output["hypothesis_review_required"])
        options = client.generate.call_args.kwargs
        self.assertEqual(options["timeout_seconds"], 30)
        self.assertEqual(
            options["schema"]["properties"]["assessment_status"],
            {"const": self.assessment["status"]},
        )
        validate_research_hypotheses(output["research"], self.assessment)

    def test_default_timeout_is_not_overridden(self):
        client = self.client()
        propose_research_hypotheses(client, self.assessment)
        self.assertNotIn("timeout_seconds", client.generate.call_args.kwargs)

    def test_invalid_configuration_starts_no_client_call(self):
        client = self.client()
        for objective in ["", " ", "x" * 501, None]:
            with self.subTest(objective=objective):
                with self.assertRaises(ValueError):
                    propose_research_hypotheses(
                        client, self.assessment, objective=objective
                    )
        for timeout in [True, 0, -1, float("nan"), float("inf"), "30"]:
            with self.subTest(timeout=timeout):
                with self.assertRaises(ValueError):
                    propose_research_hypotheses(
                        client, self.assessment, timeout_seconds=timeout
                    )
        client.generate.assert_not_called()

    def test_invalid_assessment_starts_no_client_call(self):
        client = self.client()
        changed = deepcopy(self.assessment)
        changed["status"] = "unknown"
        with self.assertRaises(ValueError):
            propose_research_hypotheses(client, changed)
        client.generate.assert_not_called()

    def test_invalid_json_and_nonfinite_values_are_rejected(self):
        for response in ["{unfinished", "null", "[]", "NaN"]:
            with self.subTest(response=response):
                client = Mock(generate=Mock(return_value=response))
                with self.assertRaises(ValueError):
                    propose_research_hypotheses(client, self.assessment)

    def test_unknown_evidence_and_unsupported_comparison_are_rejected(self):
        for field, value in [
            ("evidence_ids", ["missing/999"]),
            ("comparison", "train_arbitrary_python"),
        ]:
            changed = deepcopy(self.report)
            changed["hypotheses"][0][field] = value
            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    propose_research_hypotheses(
                        self.client(changed), self.assessment
                    )

    def test_duplicate_identifiers_and_comparisons_are_rejected(self):
        duplicate_id = deepcopy(self.report)
        second = deepcopy(duplicate_id["hypotheses"][0])
        second["comparison"] = "class_weight_none_vs_balanced"
        second["evidence_ids"] = ["target"]
        second["statement"] = (
            "Changing class_weight from none to balanced may change validation "
            "macro F1 while the model and other settings remain fixed."
        )
        duplicate_id["hypotheses"].append(second)

        duplicate_comparison = deepcopy(self.report)
        second = deepcopy(duplicate_comparison["hypotheses"][0])
        second["hypothesis_id"] = "H2"
        duplicate_comparison["hypotheses"].append(second)

        for report in [duplicate_id, duplicate_comparison]:
            with self.assertRaises(ValueError):
                propose_research_hypotheses(
                    self.client(report), self.assessment
                )

    def test_changed_objective_and_extra_fields_are_rejected(self):
        changed_objective = deepcopy(self.report)
        changed_objective["objective"] = "A different objective"
        extra_field = deepcopy(self.report)
        extra_field["measured_improvement"] = 0.2
        for report in [changed_objective, extra_field]:
            with self.assertRaises(ValueError):
                propose_research_hypotheses(
                    self.client(report), self.assessment
                )

    def test_blank_narrative_is_rejected(self):
        changed = deepcopy(self.report)
        changed["hypotheses"][0]["rationale"] = " "
        with self.assertRaises(ValueError):
            propose_research_hypotheses(
                self.client(changed), self.assessment
            )

    def test_blocked_and_review_decisions_cannot_be_overridden(self):
        blocked_X = self.X.copy()
        blocked_X["copied_target"] = self.y
        review_X = self.X.copy()
        review_X["record_code"] = [f"record-{i}" for i in range(8)]

        for X, expected in [
            (blocked_X, "blocked"),
            (review_X, "review_required"),
        ]:
            assessment = assess_classification_dataset(
                X, self.y, validation_fraction=0.5
            )
            self.assertEqual(assessment["status"], expected)

            changed = deepcopy(self.report)
            changed["assessment_status"] = "eligible_for_search"
            with self.assertRaises(ValueError):
                propose_research_hypotheses(
                    self.client(changed), assessment
                )

            changed["assessment_status"] = expected
            output = propose_research_hypotheses(
                self.client(changed), assessment
            )
            self.assertEqual(output["assessment_status"], expected)
            self.assertTrue(output["hypothesis_review_required"])

    def test_scaling_requires_numeric_features(self):
        X = pd.DataFrame({"city": ["A", "B"] * 4})
        assessment = assess_classification_dataset(
            X, self.y, validation_fraction=0.5
        )
        self.assertEqual(
            assessment["feature_recommendations"]["numeric_columns"], []
        )
        changed = deepcopy(self.report)
        changed["assessment_status"] = assessment["status"]
        with self.assertRaises(ValueError):
            propose_research_hypotheses(
                self.client(changed), assessment
            )

    def test_inputs_and_future_outputs_are_independent(self):
        original = deepcopy(self.assessment)
        client = self.client()
        output = propose_research_hypotheses(client, self.assessment)
        output["research"]["hypotheses"][0]["statement"] = "Changed"
        output["evidence"].clear()

        fresh = propose_research_hypotheses(client, self.assessment)
        self.assertEqual(self.assessment, original)
        self.assertEqual(fresh["research"], self.report)
        self.assertTrue(fresh["evidence"])


    def test_statement_must_match_selected_comparison(self):
        changed = deepcopy(self.report)
        changed["hypotheses"][0]["statement"] = (
            "Mean imputation and column removal will improve macro F1."
        )
        client = Mock(generate=Mock(return_value=json.dumps(changed)))
        with self.assertRaises(ValueError):
            propose_research_hypotheses(client, self.assessment)
        with self.assertRaises(ValueError):
            validate_research_hypotheses(changed, self.assessment)


    def test_class_weight_requires_target_evidence(self):
        changed = deepcopy(self.report)
        changed["hypotheses"][0]["comparison"] = "class_weight_none_vs_balanced"
        with self.assertRaises(ValueError):
            propose_research_hypotheses(
                self.client(changed), self.assessment
            )

        changed["hypotheses"][0]["evidence_ids"] = ["target"]
        output = propose_research_hypotheses(
            self.client(changed), self.assessment
        )
        self.assertEqual(
            output["research"]["hypotheses"][0]["evidence_ids"], ["target"]
        )
        validate_research_hypotheses(output["research"], self.assessment)

    def test_client_failure_is_visible(self):
        client = Mock(
            generate=Mock(side_effect=RuntimeError("Client unavailable"))
        )
        with self.assertRaisesRegex(RuntimeError, "Client unavailable"):
            propose_research_hypotheses(client, self.assessment)


if __name__ == "__main__":
    unittest.main()
