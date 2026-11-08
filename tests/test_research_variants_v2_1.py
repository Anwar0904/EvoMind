import json
import unittest

from sklearn.datasets import load_iris

from backend.evolution import discovery_v2_1 as d
from backend.evaluation.research_variants_v2_1 import VARIANTS, run_variant
from backend.evaluation.result_validation_v2_1 import validate_result


class MockClient:
    def __init__(self):
        self.calls = 0

    def generate(self, prompt, **kwargs):
        self.calls += 1
        payload = json.loads(prompt)

        if "candidates" in payload:
            return json.dumps({
                "candidate_id": next(iter(payload["candidates"]))
            })

        excluded = set(payload["excluded_ids"])
        return json.dumps(next(
            spec for spec in d.search_space()
            if d.digest(spec) not in excluded
        ))


class ResearchVariantsV21Tests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        dataset = load_iris(as_frame=True)
        cls.X = dataset.data
        cls.y = dataset.target
        cls.controls = dict(
            numeric_columns=list(cls.X.columns),
            categorical_columns=[],
            seed=17,
            folds=3,
            max_fits=21,
            max_calls=1,
        )

    def test_all_six_variants_validate(self):
        self.assertEqual(len(VARIANTS), 6)

        for name, (mode, feedback) in VARIANTS.items():
            with self.subTest(variant=name):
                client = (
                    MockClient()
                    if mode in {"pool", "proposal"}
                    else None
                )

                result = run_variant(
                    self.X,
                    self.y,
                    variant=name,
                    client=client,
                    **self.controls,
                )

                expected_calls = 1 if client else 0
                expected_opportunities = (
                    0 if mode == "evolution" else 1
                )

                self.assertEqual(
                    result["protocol"], "discovery-v2.1"
                )
                self.assertEqual(
                    result["measured_feedback"], feedback
                )
                self.assertEqual(
                    result["selection_opportunities"],
                    expected_opportunities
                )
                self.assertEqual(
                    result["actual_calls"], expected_calls
                )
                self.assertEqual(
                    len(result["llm_call_audit"]),
                    expected_calls
                )

                if client:
                    self.assertEqual(client.calls, 1)

                self.assertTrue(validate_result(
                    result,
                    self.X,
                    self.y,
                    variant=name,
                    controls=self.controls,
                ))

    def test_non_llm_variant_rejects_provider(self):
        with self.assertRaises(ValueError):
            run_variant(
                self.X,
                self.y,
                variant="evolution",
                client=MockClient(),
                **self.controls,
            )

    def test_variant_cannot_override_mode(self):
        with self.assertRaises(ValueError):
            run_variant(
                self.X,
                self.y,
                variant="random_selection",
                mode="pool",
                **self.controls,
            )


if __name__ == "__main__":
    unittest.main()
