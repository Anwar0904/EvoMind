import json
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock, patch

from backend.ai.proposals import propose_pipeline
from backend.evolution.llm_offspring import generate_llm_offspring


EXAMPLE_PATH = (
    Path(__file__).resolve().parents[1]
    / "contracts"
    / "examples"
    / "pipeline.v1.json"
)


class LLMDeadlineTests(unittest.TestCase):
    def setUp(self):
        self.parent = json.loads(EXAMPLE_PATH.read_text())
        self.child = deepcopy(self.parent)
        self.child["model"]["hyperparameters"]["C"] = 0.5
        self.client = Mock()
        self.client.generate.return_value = json.dumps(self.child)

    def test_proposal_passes_timeout_to_client(self):
        result = propose_pipeline(
            self.client,
            self.parent,
            "Improve macro F1",
            timeout_seconds=3,
        )

        self.assertEqual(result, self.child)
        self.assertEqual(
            self.client.generate.call_args.kwargs["timeout_seconds"], 3
        )
        self.assertIn("schema", self.client.generate.call_args.kwargs)

    def test_invalid_proposal_timeout_does_not_call_client(self):
        for timeout in (0, -1, True, "3", float("nan"), float("inf")):
            with self.subTest(timeout=timeout):
                with self.assertRaises(ValueError):
                    propose_pipeline(
                        self.client,
                        self.parent,
                        "Improve macro F1",
                        timeout_seconds=timeout,
                    )

        self.client.generate.assert_not_called()

    @patch("backend.evolution.llm_offspring.perf_counter", return_value=10)
    def test_expired_deadline_starts_no_proposal(self, clock):
        result = generate_llm_offspring(
            self.client,
            [self.parent],
            "Improve macro F1",
            deadline_at=10,
        )

        self.client.generate.assert_not_called()
        self.assertEqual(result["attempts"], [])
        self.assertEqual(result["unattempted_count"], 1)
        self.assertTrue(result["deadline_exhausted"])

    @patch("backend.evolution.llm_offspring.perf_counter")
    def test_remaining_time_is_passed_and_next_parent_is_skipped(self, clock):
        clock.side_effect = [10, 12, 12]
        second_parent = deepcopy(self.parent)
        second_parent["model"]["hyperparameters"]["C"] = 10.0

        result = generate_llm_offspring(
            self.client,
            [self.parent, second_parent],
            "Improve macro F1",
            deadline_at=12,
        )

        self.assertEqual(self.client.generate.call_count, 1)
        self.assertEqual(
            self.client.generate.call_args.kwargs["timeout_seconds"], 2
        )
        self.assertEqual(result["candidates"], [self.child])
        self.assertEqual(result["unattempted_count"], 1)
        self.assertTrue(result["deadline_exhausted"])

    @patch("backend.evolution.llm_offspring.perf_counter")
    def test_failed_call_does_not_start_next_parent_after_deadline(self, clock):
        clock.side_effect = [10, 12, 12]
        self.client.generate.side_effect = RuntimeError("Request timed out")

        result = generate_llm_offspring(
            self.client,
            [self.parent, self.parent],
            "Improve macro F1",
            deadline_at=12,
        )

        self.assertEqual(self.client.generate.call_count, 1)
        self.assertEqual(result["attempts"][0]["status"], "failed")
        self.assertEqual(result["unattempted_count"], 1)
        self.assertTrue(result["deadline_exhausted"])

    def test_invalid_deadline_does_not_call_client(self):
        for deadline in (True, "12", float("nan"), float("inf")):
            with self.subTest(deadline=deadline):
                with self.assertRaises(ValueError):
                    generate_llm_offspring(
                        self.client,
                        [self.parent],
                        "Improve macro F1",
                        deadline_at=deadline,
                    )

        self.client.generate.assert_not_called()


if __name__ == "__main__":
    unittest.main()
