import json
import unittest

from sklearn.datasets import load_iris

from backend.evolution import discovery_v2_1 as d


class DiscoveryV21FairnessTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        data = load_iris(as_frame=True)
        cls.X = data.data
        cls.y = data.target

    def run_search(self, *, mode="pool", client=None,
                   max_fits=21, max_calls=1, **extra):
        return d.run(
            self.X,
            self.y,
            numeric_columns=list(self.X.columns),
            categorical_columns=[],
            mode=mode,
            client=client,
            seed=17,
            folds=3,
            max_fits=max_fits,
            max_calls=max_calls,
            **extra,
        )

    def test_valid_pool_selection(self):
        class Client:
            def generate(self, prompt, **kwargs):
                pool = json.loads(prompt)["candidates"]
                return json.dumps({
                    "candidate_id": next(iter(pool))
                })

        result = self.run_search(client=Client())

        self.assertEqual(result["protocol"], "discovery-v2.1")
        self.assertEqual(result["selection_opportunities"], 1)
        self.assertEqual(result["actual_calls"], 1)
        self.assertEqual(result["decisions"][0]["status"], "accepted")
        self.assertEqual(
            result["decisions"][0]["opportunity_index"], 0
        )
        self.assertEqual(result["records"][5]["origin"], "llm_pool")

    def test_valid_proposal_selection(self):
        class Client:
            def generate(self, prompt, **kwargs):
                known = set(json.loads(prompt)["excluded_ids"])
                spec = next(
                    s for s in d.search_space()
                    if d.digest(s) not in known
                )
                return json.dumps(spec)

        result = self.run_search(
            mode="proposal", client=Client()
        )

        self.assertEqual(result["selection_opportunities"], 1)
        self.assertEqual(result["actual_calls"], 1)
        self.assertEqual(result["decisions"][0]["status"], "accepted")
        self.assertEqual(
            result["records"][5]["origin"], "llm_proposal"
        )

    def test_invalid_response_consumes_opportunity(self):
        class Client:
            def generate(self, *args, **kwargs):
                return '{"candidate_id":'

        result = self.run_search(
            client=Client(), max_fits=27
        )

        self.assertEqual(result["selection_opportunities"], 1)
        self.assertEqual(result["actual_calls"], 1)
        self.assertEqual(len(result["decisions"]), 1)
        self.assertEqual(
            result["decisions"][0]["reason"], "invalid_json"
        )
        self.assertNotEqual(
            result["records"][5]["origin"], "llm_pool"
        )

    def test_provider_failure_consumes_opportunity(self):
        class Client:
            def generate(self, *args, **kwargs):
                raise RuntimeError("offline simulated failure")

        result = self.run_search(
            client=Client(), max_fits=27
        )

        self.assertEqual(result["selection_opportunities"], 1)
        self.assertEqual(result["actual_calls"], 1)
        self.assertEqual(len(result["decisions"]), 1)
        self.assertEqual(
            result["decisions"][0]["reason"], "provider_error"
        )
        self.assertEqual(
            result["decisions"][0]["error_type"], "RuntimeError"
        )
        self.assertNotEqual(
            result["records"][5]["origin"], "llm_pool"
        )

    def test_two_skipped_requests_use_two_opportunities(self):
        class NeverCall:
            def generate(self, *args, **kwargs):
                raise AssertionError(
                    "Provider must not be called"
                )

        result = self.run_search(
            client=NeverCall(),
            max_fits=27,
            max_calls=2,
            max_request_bytes=1,
        )

        self.assertEqual(result["selection_opportunities"], 2)
        self.assertEqual(result["actual_calls"], 0)
        self.assertEqual(
            [item["attempt"] for item in result["decisions"]],
            [0, 2],
        )
        self.assertEqual(
            [
                item["opportunity_index"]
                for item in result["decisions"]
            ],
            [0, 1],
        )
        self.assertTrue(all(
            item["status"] == "skipped"
            for item in result["decisions"]
        ))

    def test_random_control_is_reproducible(self):
        a = self.run_search(
            mode="random", max_fits=27, max_calls=2
        )
        b = self.run_search(
            mode="random", max_fits=27, max_calls=2
        )

        self.assertEqual(a, b)
        self.assertEqual(a["selection_opportunities"], 2)
        self.assertEqual(a["actual_calls"], 0)
        self.assertEqual(len(a["decisions"]), 0)
        self.assertEqual(
            sum(
                r["origin"] == "random_selection"
                for r in a["records"]
            ),
            2,
        )


if __name__ == "__main__":
    unittest.main()
