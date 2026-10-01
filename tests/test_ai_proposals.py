import json
import unittest
from pathlib import Path
from unittest.mock import Mock

from backend.ai.proposals import propose_pipeline


EXAMPLE_PATH = (
    Path(__file__).resolve().parents[1]
    / "contracts"
    / "examples"
    / "pipeline.v1.json"
)


class PipelineProposalTests(unittest.TestCase):
    def setUp(self):
        self.current = json.loads(EXAMPLE_PATH.read_text(encoding="utf-8"))

    def test_valid_proposal_is_returned(self):
        candidate = json.loads(json.dumps(self.current))
        candidate["model"]["hyperparameters"]["C"] = 0.5
        client = Mock()
        client.generate.return_value = json.dumps(candidate)

        result = propose_pipeline(client, self.current, "Improve macro F1")

        self.assertEqual(result, candidate)
        client.generate.assert_called_once()

    def test_non_json_response_is_rejected(self):
        client = Mock()
        client.generate.return_value = "Here is my suggestion"

        with self.assertRaisesRegex(ValueError, "valid JSON"):
            propose_pipeline(client, self.current, "Improve macro F1")

    def test_unsupported_model_is_rejected(self):
        candidate = json.loads(json.dumps(self.current))
        candidate["model"]["name"] = "unsupported_model"
        client = Mock()
        client.generate.return_value = json.dumps(candidate)

        with self.assertRaisesRegex(ValueError, "proposed pipeline is invalid"):
            propose_pipeline(client, self.current, "Improve macro F1")

    def test_invalid_current_pipeline_is_rejected_before_llm_call(self):
        client = Mock()

        with self.assertRaisesRegex(ValueError, "current pipeline is invalid"):
            propose_pipeline(client, {}, "Improve macro F1")

        client.generate.assert_not_called()


if __name__ == "__main__":
    unittest.main()
