from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import Mock

from backend.agents.comparison_execution import memory_record_hash
from backend.ai.benchmark_client import (
    GridBoundedBenchmarkClient, LLMCallBudgetExceeded,
    LLMSearchSpaceExhausted,
)
from backend.evolution.llm_offspring import generate_llm_offspring
from backend.evolution.search_space import (
    ClassificationSpaceClient, canonical_grid_candidate,
    classification_search_space,
)


ROOT = Path(__file__).resolve().parents[1]


class ProposalNumericCanonicalizationTests(unittest.TestCase):
    def setUp(self):
        self.reference = json.loads(
            (ROOT / "contracts/examples/pipeline.v1.json").read_text(
                encoding="utf-8"
            )
        )
        self.reference["model"]["hyperparameters"].update(C=1.0, max_iter=5000)
        self.schema = json.loads(
            (ROOT / "contracts/pipeline.v1.schema.json").read_text(
                encoding="utf-8"
            )
        )
        self.space = classification_search_space(self.reference)
        self.forest = deepcopy(self.space["reference_pipelines"][1])
        self.provider = Mock()
        self.provider.last_response_metadata = None

    def client(self, *, mixed=True, max_calls=2):
        return GridBoundedBenchmarkClient(
            self.provider, self.reference, max_calls=max_calls,
            search_space=self.space if mixed else None,
        )

    def test_logistic_numeric_variants_use_declared_types_in_both_modes(self):
        candidate = deepcopy(self.reference)
        candidate["model"]["hyperparameters"].update(C=1, max_iter=5000.0)
        raw = json.dumps(candidate)
        for mixed in (False, True):
            with self.subTest(mixed=mixed):
                self.provider.generate.return_value = raw
                client = self.client(mixed=mixed)
                returned = client.generate("Propose", schema=self.schema)
                canonical = json.loads(returned)
                parameters = canonical["model"]["hyperparameters"]
                self.assertIs(type(parameters["C"]), float)
                self.assertIs(type(parameters["max_iter"]), int)
                self.assertEqual(
                    memory_record_hash(canonical),
                    memory_record_hash(self.reference),
                )
                self.assertIs(client.calls[0]["response_normalized"], True)
                self.assertEqual(
                    client.calls[0]["response_sha256"], memory_record_hash(raw)
                )

    def test_forest_integer_parameters_are_restored_without_rounding(self):
        candidate = deepcopy(self.forest)
        parameters = candidate["model"]["hyperparameters"]
        for name in ("n_estimators", "min_samples_leaf", "random_state"):
            parameters[name] = float(parameters[name])
        self.provider.generate.return_value = json.dumps(candidate)
        canonical = json.loads(
            self.client().generate("Propose", schema=self.schema)
        )
        self.assertEqual(memory_record_hash(canonical), memory_record_hash(self.forest))
        for name in ("n_estimators", "min_samples_leaf", "random_state"):
            self.assertIs(type(canonical["model"]["hyperparameters"][name]), int)

    def test_invalid_numeric_values_and_changed_controls_remain_rejected(self):
        variants = []
        for value in (True, "1", 0.3, float("nan"), float("inf")):
            candidate = deepcopy(self.reference)
            candidate["model"]["hyperparameters"]["C"] = value
            variants.append(candidate)
        for value in (100.5, 75, True):
            candidate = deepcopy(self.forest)
            candidate["model"]["hyperparameters"]["n_estimators"] = value
            variants.append(candidate)
        candidate = deepcopy(self.reference)
        candidate["model"]["hyperparameters"]["max_iter"] = 6000.0
        variants.append(candidate)
        candidate = deepcopy(self.forest)
        candidate["model"]["hyperparameters"]["random_state"] = 43.0
        variants.append(candidate)
        for index, candidate in enumerate(variants):
            with self.subTest(index=index):
                with self.assertRaises(ValueError):
                    canonical_grid_candidate(candidate, self.space["candidates"])

    def test_duplicate_numeric_variant_is_rejected_in_both_modes(self):
        schema = deepcopy(self.schema)
        schema.setdefault("allOf", []).append({
            "not": {"enum": [deepcopy(self.reference)]}
        })
        candidate = deepcopy(self.reference)
        candidate["model"]["hyperparameters"]["C"] = 1
        self.provider.generate.return_value = json.dumps(candidate)
        for mixed in (False, True):
            with self.subTest(mixed=mixed):
                client = self.client(mixed=mixed)
                with self.assertRaises(ValueError):
                    client.generate("Propose", schema=schema)
                self.assertEqual(client.model_calls, 1)
                self.assertEqual(
                    client.calls[0]["rejection_reason"], "request_schema_violation"
                )

    def test_generic_space_wrapper_normalizes_and_respects_exclusion(self):
        candidate = deepcopy(self.reference)
        candidate["model"]["hyperparameters"]["C"] = 1
        self.provider.generate.return_value = json.dumps(candidate)
        wrapper = ClassificationSpaceClient(self.provider, self.space)
        returned = wrapper.generate("Propose", schema=self.schema)
        self.assertEqual(
            memory_record_hash(json.loads(returned)),
            memory_record_hash(self.reference),
        )
        schema = deepcopy(self.schema)
        schema.setdefault("allOf", []).append({
            "not": {"enum": [deepcopy(self.reference)]}
        })
        with self.assertRaises(ValueError):
            wrapper.generate("Propose", schema=schema)

    def test_offspring_returns_canonical_novel_candidate_and_blocks_known_variant(self):
        candidate = deepcopy(self.reference)
        candidate["model"]["hyperparameters"]["C"] = 10
        self.provider.generate.return_value = json.dumps(candidate)
        result = generate_llm_offspring(
            self.client(), [self.reference], "Improve validation macro F1"
        )
        self.assertEqual(result["attempts"][0]["status"], "proposed")
        self.assertEqual(len(result["candidates"]), 1)
        canonical = result["candidates"][0]
        self.assertIs(type(canonical["model"]["hyperparameters"]["C"]), float)
        self.assertIn(
            memory_record_hash(canonical),
            {memory_record_hash(item) for item in self.space["candidates"]},
        )
        blocked = generate_llm_offspring(
            self.client(), [self.reference], "Improve validation macro F1",
            excluded_pipelines=[canonical],
        )
        self.assertEqual(blocked["candidates"], [])
        self.assertEqual(blocked["attempts"][0]["status"], "failed")

    def test_normalization_preserves_snapshots_and_unchanged_responses(self):
        candidate = deepcopy(self.reference)
        candidate["model"]["hyperparameters"]["C"] = 1
        original_candidate = deepcopy(candidate)
        original_space_hash = memory_record_hash(self.space)
        canonical = canonical_grid_candidate(candidate, self.space["candidates"])
        canonical["model"]["hyperparameters"]["C"] = 999
        self.assertEqual(candidate, original_candidate)
        self.assertEqual(memory_record_hash(self.space), original_space_hash)

        raw = json.dumps(self.reference, indent=2)
        self.provider.generate.return_value = raw
        client = self.client()
        self.assertEqual(client.generate("Propose", schema=self.schema), raw)
        self.assertIs(client.calls[0]["response_normalized"], False)

    def test_call_cap_and_exhausted_space_still_prevent_provider_calls(self):
        candidate = deepcopy(self.reference)
        candidate["model"]["hyperparameters"]["C"] = 1
        self.provider.generate.return_value = json.dumps(candidate)
        client = self.client(max_calls=1)
        client.generate("First", schema=self.schema)
        calls_before = self.provider.generate.call_count
        with self.assertRaises(LLMCallBudgetExceeded):
            client.generate("Second", schema=self.schema)
        self.assertEqual(self.provider.generate.call_count, calls_before)

        schema = deepcopy(self.schema)
        schema.setdefault("allOf", []).append({
            "not": {"enum": deepcopy(self.space["candidates"])}
        })
        fresh = self.client()
        with self.assertRaises(LLMSearchSpaceExhausted):
            fresh.generate("Exhausted", schema=schema)
        self.assertEqual(fresh.model_calls, 0)
        self.assertEqual(self.provider.generate.call_count, calls_before)


if __name__ == "__main__":
    unittest.main()
