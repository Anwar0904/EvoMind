import json
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock

from backend.evolution.llm_offspring import generate_llm_offspring


EXAMPLE_PATH = (
    Path(__file__).resolve().parents[1]
    / "contracts"
    / "examples"
    / "pipeline.v1.json"
)


class LLMOffspringTests(unittest.TestCase):
    def setUp(self):
        first = json.loads(EXAMPLE_PATH.read_text(encoding="utf-8"))
        second = deepcopy(first)
        second["model"]["hyperparameters"]["C"] = 0.1
        self.parents = [first, second]
        self.child = deepcopy(first)
        self.child["model"]["hyperparameters"]["C"] = 0.5
        self.client = Mock()

    def propose(self):
        return generate_llm_offspring(
            self.client, self.parents, "Improve macro F1"
        )

    def test_same_child_from_two_parents_is_returned_once(self):
        self.client.generate.return_value = json.dumps(self.child)
        result = self.propose()

        self.assertEqual(result["candidates"], [self.child])
        self.assertEqual(
            [attempt["status"] for attempt in result["attempts"]],
            ["proposed", "skipped_duplicate"],
        )
        self.assertEqual(self.client.generate.call_count, 2)

    def test_existing_parent_is_not_returned_as_new_offspring(self):
        self.client.generate.return_value = json.dumps(self.parents[0])
        result = self.propose()

        self.assertEqual(result["candidates"], [])
        self.assertTrue(all(
            attempt["status"] == "skipped_duplicate"
            for attempt in result["attempts"]
        ))

    def test_invalid_proposal_is_recorded_and_next_parent_is_tried(self):
        self.client.generate.side_effect = [
            '{"unsupported": true}',
            json.dumps(self.child),
        ]
        result = self.propose()

        self.assertEqual(result["attempts"][0]["status"], "failed")
        self.assertEqual(result["attempts"][0]["error_type"], "ValueError")
        self.assertEqual(result["candidates"], [self.child])

    def test_connection_failure_does_not_stop_other_parent(self):
        self.client.generate.side_effect = [
            RuntimeError("Model unavailable"),
            json.dumps(self.child),
        ]
        result = self.propose()

        self.assertEqual(result["attempts"][0]["error_type"], "RuntimeError")
        self.assertEqual(result["attempts"][1]["status"], "proposed")

    def test_invalid_inputs_do_not_call_llm(self):
        for parents, objective in (
            ([], "Improve macro F1"),
            ([{}], "Improve macro F1"),
            (self.parents, " "),
        ):
            with self.subTest(parents=parents, objective=objective):
                with self.assertRaises(ValueError):
                    generate_llm_offspring(self.client, parents, objective)
        self.client.generate.assert_not_called()


if __name__ == "__main__":
    unittest.main()
