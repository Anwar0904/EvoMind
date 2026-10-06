from copy import deepcopy
import json
from pathlib import Path
import unittest

from backend.agents.comparison_execution import memory_record_hash
from backend.evolution.candidate_pool import build_unseen_candidate_pool
from backend.evolution.search_space import classification_search_space
from backend.ml.validation import validate_pipeline


ROOT = Path(__file__).resolve().parents[1]


class CandidatePoolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        reference = json.loads(
            (ROOT / "contracts/examples/pipeline.v1.json").read_text()
        )
        reference["model"]["hyperparameters"].update(C=1.0, max_iter=5000)
        cls.space = classification_search_space(reference)

    def test_members_are_valid_unique_canonical_and_bounded(self):
        pool = build_unseen_candidate_pool(self.space, [], limit=12)
        allowed = {memory_record_hash(p) for p in self.space["candidates"]}
        ids = [entry["candidate_id"] for entry in pool["candidates"]]
        self.assertEqual(len(ids), 12)
        self.assertEqual(len(set(ids)), 12)
        self.assertTrue(set(ids) <= allowed)
        self.assertEqual(pool["status"], "ready")
        for entry in pool["candidates"]:
            self.assertEqual(entry["candidate_id"], memory_record_hash(entry["pipeline"]))
            self.assertFalse(validate_pipeline(entry["pipeline"]))
        self.assertEqual(pool["remaining_count"], self.space["candidate_count"])
        self.assertEqual(pool["omitted_count"], pool["remaining_count"] - 12)
        json.dumps(pool, allow_nan=False)

    def test_supplied_evaluated_failed_and_pending_members_are_all_excluded(self):
        initial = build_unseen_candidate_pool(self.space, [], limit=8)
        known = [entry["pipeline"] for entry in initial["candidates"]]
        excluded = {entry["candidate_id"] for entry in initial["candidates"]}
        pool = build_unseen_candidate_pool(self.space, known, limit=8)
        self.assertTrue(excluded.isdisjoint(
            entry["candidate_id"] for entry in pool["candidates"]
        ))
        self.assertEqual(pool["excluded_count"], 8)
        self.assertEqual(pool["remaining_count"], self.space["candidate_count"] - 8)

    def test_equivalent_numeric_spellings_and_repeated_exclusions_count_once(self):
        reference = deepcopy(self.space["reference_pipelines"][0])
        variant = deepcopy(reference)
        variant["model"]["hyperparameters"].update(C=1, max_iter=5000.0)
        first = build_unseen_candidate_pool(self.space, [reference])
        second = build_unseen_candidate_pool(self.space, [variant, reference])
        self.assertEqual(first["candidates"], second["candidates"])
        self.assertEqual(first["excluded_sha256"], second["excluded_sha256"])
        self.assertEqual(second["known_count"], 2)
        self.assertEqual(second["excluded_count"], 1)

    def test_same_seed_and_reordered_known_members_reproduce_snapshot(self):
        known = self.space["reference_pipelines"]
        first = build_unseen_candidate_pool(self.space, known, random_seed=17)
        second = build_unseen_candidate_pool(self.space, list(reversed(known)), random_seed=17)
        self.assertEqual(first, second)
        other = build_unseen_candidate_pool(self.space, known, random_seed=23)
        self.assertNotEqual(first["candidates"], other["candidates"])
        self.assertNotEqual(first["pool_sha256"], other["pool_sha256"])

    def test_partial_and_complete_exhaustion_return_no_repeated_candidates(self):
        members = self.space["candidates"]
        partial = build_unseen_candidate_pool(self.space, members[:-2], limit=10)
        self.assertEqual(partial["selected_count"], 2)
        self.assertEqual(partial["remaining_count"], 2)
        self.assertEqual(partial["omitted_count"], 0)
        self.assertEqual(
            {entry["candidate_id"] for entry in partial["candidates"]},
            {memory_record_hash(p) for p in members[-2:]},
        )
        full = build_unseen_candidate_pool(self.space, members)
        self.assertEqual(full["status"], "exhausted")
        self.assertEqual(full["remaining_count"], 0)
        self.assertEqual(full["candidates"], [])

    def test_inputs_and_returned_snapshots_are_independent(self):
        space = deepcopy(self.space)
        known = deepcopy(space["reference_pipelines"])
        before = deepcopy((space, known))
        pool = build_unseen_candidate_pool(space, known)
        self.assertEqual((space, known), before)
        pool["candidates"][0]["pipeline"]["preprocessing"]["numeric"]["scaler"] = "changed"
        self.assertEqual((space, known), before)
        self.assertNotEqual(pool, build_unseen_candidate_pool(space, known))

    def test_snapshot_hash_detects_changed_payload(self):
        pool = build_unseen_candidate_pool(self.space, [])
        digest = pool.pop("pool_sha256")
        self.assertEqual(digest, memory_record_hash(pool))
        pool["random_seed"] += 1
        self.assertNotEqual(digest, memory_record_hash(pool))

    def test_invalid_controls_are_rejected(self):
        for limit in (True, 0, 51, 1.5, "10", None):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                build_unseen_candidate_pool(self.space, [], limit=limit)
        for seed in (True, -1, 2**32, 1.5, "42", None):
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                build_unseen_candidate_pool(self.space, [], random_seed=seed)

    def test_invalid_or_other_grid_exclusions_fail_closed(self):
        changed = deepcopy(self.space["reference_pipelines"][0])
        changed["model"]["hyperparameters"]["C"] = 0.3
        for known in (None, {}, [None], [{}], [changed]):
            with self.subTest(known=known), self.assertRaises(ValueError):
                build_unseen_candidate_pool(self.space, known)

    def test_modified_search_space_is_rejected(self):
        changed = deepcopy(self.space)
        changed["candidates"].pop()
        with self.assertRaises(ValueError):
            build_unseen_candidate_pool(changed, [])


if __name__ == "__main__":
    unittest.main()
