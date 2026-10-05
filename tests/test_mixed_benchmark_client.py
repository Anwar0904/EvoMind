from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import Mock

from jsonschema import Draft202012Validator

from backend.ai.benchmark_client import (
    GridBoundedBenchmarkClient, LLMSearchSpaceExhausted,
)
from backend.evolution.search_space import (
    classification_search_space, constrain_classification_schema,
)


ROOT = Path(__file__).resolve().parents[1]


class MixedBenchmarkClientTests(unittest.TestCase):
    def setUp(self):
        self.reference = json.loads(
            (ROOT / "contracts/examples/pipeline.v1.json").read_text()
        )
        self.reference["model"]["hyperparameters"]["max_iter"] = 5000
        self.schema = json.loads(
            (ROOT / "contracts/pipeline.v1.schema.json").read_text()
        )
        self.space = classification_search_space(
            self.reference, forest_random_state=17,
        )
        self.forest = self.space["reference_pipelines"][1]
        self.provider = Mock()

    def client(self):
        return GridBoundedBenchmarkClient(
            self.provider, self.reference,
            search_space=self.space, max_calls=2,
        )

    def test_compact_schema_accepts_every_declared_candidate(self):
        original = deepcopy(self.schema)
        bounded = constrain_classification_schema(self.schema, self.space)
        validator = Draft202012Validator(bounded)
        self.assertTrue(all(
            validator.is_valid(item) for item in self.space["candidates"]
        ))
        self.assertEqual(self.schema, original)
        self.assertLess(len(json.dumps(bounded)), 10000)

    def test_both_families_can_be_returned_and_metered(self):
        self.provider.generate.side_effect = [
            json.dumps(self.reference), json.dumps(self.forest),
        ]
        client = self.client()
        for expected in (self.reference, self.forest):
            response = client.generate("Propose", schema=self.schema)
            self.assertEqual(json.loads(response), expected)
        self.assertEqual(client.model_calls, 2)
        self.assertEqual(self.provider.generate.call_count, 2)
        self.assertTrue(all(
            call["status"] == "valid_grid_proposal" for call in client.calls
        ))
        for call in self.provider.generate.call_args_list:
            self.assertIn("random_forest", call.args[0])

    def test_outside_grid_or_changed_fixed_controls_are_rejected(self):
        altered = []
        candidate = deepcopy(self.reference)
        candidate["model"]["hyperparameters"]["max_iter"] = 6000
        altered.append(candidate)
        candidate = deepcopy(self.forest)
        candidate["model"]["hyperparameters"]["random_state"] = 23
        altered.append(candidate)
        candidate = deepcopy(self.forest)
        candidate["model"]["hyperparameters"]["n_estimators"] = 75
        altered.append(candidate)
        for candidate in altered:
            with self.subTest(model=candidate["model"]):
                self.provider.generate.return_value = json.dumps(candidate)
                client = self.client()
                with self.assertRaisesRegex(ValueError, "outside"):
                    client.generate("Propose", schema=self.schema)
                self.assertEqual(client.model_calls, 1)
                self.assertEqual(client.calls[0]["status"], "failed_or_rejected")

    def test_duplicate_exclusion_is_enforced_when_provider_ignores_schema(self):
        schema = deepcopy(self.schema)
        schema.setdefault("allOf", []).append({
            "not": {"enum": [deepcopy(self.forest)]},
        })
        self.provider.generate.return_value = json.dumps(self.forest)
        client = self.client()
        with self.assertRaisesRegex(ValueError, "outside"):
            client.generate("Propose unseen candidate", schema=schema)
        self.assertEqual(client.model_calls, 1)
        self.assertEqual(self.provider.generate.call_count, 1)

    def test_exhausted_space_starts_no_provider_call(self):
        schema = deepcopy(self.schema)
        schema.setdefault("allOf", []).append({
            "not": {"enum": deepcopy(self.space["candidates"])},
        })
        client = self.client()
        with self.assertRaises(LLMSearchSpaceExhausted):
            client.generate("Propose", schema=schema)
        self.provider.generate.assert_not_called()
        self.assertEqual(client.model_calls, 0)
        self.assertEqual(client.calls[0]["status"], "search_space_exhausted")

    def test_forest_reference_and_input_snapshots_are_supported(self):
        space = classification_search_space(
            self.forest, forest_random_state=17,
        )
        original = deepcopy(space)
        client = GridBoundedBenchmarkClient(
            self.provider, self.forest, search_space=space,
        )
        space["candidates"].clear()
        space["reference_pipelines"][0]["model"]["hyperparameters"]["random_state"] = 99
        self.provider.generate.return_value = json.dumps(self.forest)
        response = client.generate("Propose", schema=self.schema)
        self.assertEqual(json.loads(response), self.forest)
        self.assertEqual(client.search_space, original)


if __name__ == "__main__":
    unittest.main()
