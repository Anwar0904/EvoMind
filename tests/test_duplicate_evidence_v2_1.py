import copy
import json
import unittest
from sklearn.datasets import load_iris
from backend.evolution import discovery_v2_1 as d
from backend.evolution.guidance_request_v2_1 import request_candidate
from backend.evaluation.research_variants_v2_1 import run_variant
from backend.evaluation.result_validation_v2_1 import validate_result


class DuplicateEvidenceTests(unittest.TestCase):
    def test_request_logs_duplicate_identity_for_both_modes(self):
        grid = d.search_space()
        ident = d.digest(grid[0])
        for mode in ("pool", "proposal"):
            class Client:
                def generate(self, *args, **kwargs):
                    return json.dumps(
                        {"candidate_id": ident}
                        if mode == "pool" else grid[0]
                    )
            proposed, decision = request_candidate(
                Client(), {}, {},
                {d.digest(grid[1]): grid[1]}, {ident}, grid,
                mode=mode, timeout_seconds=1,
                max_request_bytes=24000,
            )
            self.assertIsNone(proposed)
            self.assertEqual(
                decision["reason"], "repeated_configuration"
            )
            self.assertEqual(
                decision["rejected_candidate_id"], ident
            )
            self.assertNotIn("candidate_id", decision)

    def test_valid_proposal_has_no_duplicate_evidence(self):
        grid = d.search_space()
        ident = d.digest(grid[0])
        class Client:
            def generate(self, *args, **kwargs):
                return json.dumps(grid[0])
        proposed, decision = request_candidate(
            Client(), {}, {}, {ident: grid[0]}, set(), grid,
            mode="proposal", timeout_seconds=1,
            max_request_bytes=24000,
        )
        self.assertEqual(proposed, grid[0])
        self.assertEqual(decision["status"], "accepted")
        self.assertNotIn("rejected_candidate_id", decision)

    def test_duplicate_fallback_and_tamper_detection(self):
        data = load_iris(as_frame=True)
        X, y = data.data, data.target
        controls = dict(
            numeric_columns=list(X), categorical_columns=[],
            seed=17, folds=3, max_fits=18, max_calls=1,
        )
        class Client:
            calls = 0
            def generate(self, prompt, **kwargs):
                self.calls += 1
                return json.dumps(
                    json.loads(prompt)["feedback"][0]["pipeline"]
                )
        client = Client()
        result = run_variant(
            X, y, variant="proposal_with_feedback",
            client=client, **controls,
        )
        decision = result["decisions"][0]
        known = {
            r["candidate_id"] for r in result["records"][:5]
        }
        self.assertIn(decision["rejected_candidate_id"], known)
        self.assertEqual(client.calls, 1)
        self.assertEqual(result["actual_calls"], 1)
        self.assertEqual(result["selection_opportunities"], 1)
        self.assertEqual(result["actual_fits"], 18)
        self.assertNotIn(
            result["records"][5]["origin"],
            ("llm_pool", "llm_proposal"),
        )
        self.assertTrue(validate_result(
            result, X, y,
            variant="proposal_with_feedback", controls=controls,
        ))
        for replacement in (None, "0" * 64):
            bad = copy.deepcopy(result)
            if replacement is None:
                del bad["decisions"][0]["rejected_candidate_id"]
            else:
                bad["decisions"][0]["rejected_candidate_id"] = replacement
            bad["result_sha256"] = d.digest({
                k: v for k, v in bad.items()
                if k != "result_sha256"
            })
            with self.assertRaisesRegex(
                ValueError, "duplicate must reference"
            ):
                validate_result(
                    bad, X, y,
                    variant="proposal_with_feedback",
                    controls=controls,
                )


if __name__ == "__main__":
    unittest.main()
