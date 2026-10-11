import copy
import unittest

from sklearn.datasets import load_iris

from backend.evolution.discovery_v2_1 import digest
from backend.evaluation.research_variants_v2_1 import run_variant
from backend.evaluation.result_validation_v2_1 import validate_result


class ResultValidationV21Tests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        data = load_iris(as_frame=True)
        cls.X = data.data
        cls.y = data.target
        cls.controls = {
            "numeric_columns": list(cls.X.columns),
            "categorical_columns": [],
            "seed": 17,
            "folds": 3,
            "max_fits": 21,
            "max_calls": 1,
        }

    def test_random_result_validates(self):
        result = run_variant(
            self.X, self.y,
            variant="random_selection",
            **self.controls,
        )

        self.assertEqual(result["protocol"], "discovery-v2.1")
        self.assertEqual(result["selection_opportunities"], 1)
        self.assertEqual(result["actual_calls"], 0)

        self.assertTrue(validate_result(
            result, self.X, self.y,
            variant="random_selection",
            controls=self.controls,
        ))

    def test_tampered_opportunity_count_rejected(self):
        result = run_variant(
            self.X, self.y,
            variant="random_selection",
            **self.controls,
        )

        bad = copy.deepcopy(result)
        bad["selection_opportunities"] = 0

        # Recalculate the checksum to ensure that
        # semantic validation catches the manipulation.
        bad["result_sha256"] = digest({
            k: v for k, v in bad.items()
            if k != "result_sha256"
        })

        with self.assertRaises(ValueError):
            validate_result(
                bad, self.X, self.y,
                variant="random_selection",
                controls=self.controls,
            )

    def test_skipped_request_accounting(self):
        class NeverCall:
            def generate(self, *args, **kwargs):
                raise AssertionError("Provider must not be called")

        controls = self.controls | {"max_request_bytes": 1}

        result = run_variant(
            self.X, self.y,
            variant="pool_with_feedback",
            client=NeverCall(),
            **controls,
        )

        self.assertEqual(result["selection_opportunities"], 1)
        self.assertEqual(result["actual_calls"], 0)
        self.assertEqual(len(result["decisions"]), 1)

        self.assertTrue(validate_result(
            result, self.X, self.y,
            variant="pool_with_feedback",
            controls=controls,
        ))

    def test_provider_failure_accounting(self):
        class FailingClient:
            def generate(self, *args, **kwargs):
                raise RuntimeError("Simulated offline failure")

        result = run_variant(
            self.X, self.y,
            variant="pool_with_feedback",
            client=FailingClient(),
            **self.controls,
        )

        self.assertEqual(result["selection_opportunities"], 1)
        self.assertEqual(result["actual_calls"], 1)
        self.assertEqual(len(result["decisions"]), 1)

        self.assertTrue(validate_result(
            result, self.X, self.y,
            variant="pool_with_feedback",
            controls=self.controls,
        ))


if __name__ == "__main__":
    unittest.main()
