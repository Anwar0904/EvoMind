import unittest

from sklearn.datasets import load_iris
from backend.evolution import discovery_v2_1 as discovery_v2


class SelectionOpportunityTests(unittest.TestCase):

    def test_skipped_request_consumes_selection_opportunity(self):
        class NeverCall:
            def __init__(self):
                self.calls = 0

            def generate(self, *args, **kwargs):
                self.calls += 1
                raise AssertionError(
                    "Provider must not be contacted"
                )

        data = load_iris(as_frame=True)
        client = NeverCall()

        result = discovery_v2.run(
            data.data,
            data.target,
            numeric_columns=list(data.data.columns),
            categorical_columns=[],
            mode="pool",
            client=client,
            seed=17,
            folds=3,
            max_fits=27,
            max_calls=1,
            max_request_bytes=1,
        )

        self.assertEqual(client.calls, 0)
        self.assertEqual(result["actual_calls"], 0)

        self.assertEqual(
            [item["attempt"] for item in result["decisions"]],
            [0],
            "A skipped request must consume its scheduled "
            "selection opportunity.",
        )


if __name__ == "__main__":
    unittest.main()
