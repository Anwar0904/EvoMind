from copy import deepcopy
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from scripts.prepare_candidate_selection_pilot import (
    build_pilot_manifest, validate_pilot_manifest, save_pilot_manifest,
)
from backend.memory.assessment_records import memory_record_hash


class CandidatePilotPreparationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        code = {
            "git_metadata_status": "available",
            "working_tree_dirty": False,
            "code_commit": "c" * 40,
        }
        with patch(
            "backend.evolution.candidate_records.current_search_environment",
            return_value={"fixture": True},
        ), patch(
            "backend.evolution.candidate_records.collect_code_provenance",
            return_value=code,
        ), patch(
            "backend.ai.factory.create_llm_client",
            side_effect=AssertionError("No provider construction"),
        ), patch(
            "backend.evaluation.candidate_pairs.run_candidate_pair",
            side_effect=AssertionError("No execution"),
        ):
            cls.manifest = build_pilot_manifest()

    def rehash(self, manifest):
        source = deepcopy(manifest)
        source.pop("manifest_sha256")
        manifest["manifest_sha256"] = memory_record_hash(source)

    def test_matrix_and_zero_execution(self):
        manifest = self.manifest
        self.assertEqual(len(manifest["cases"]), 15)
        self.assertEqual(manifest["strategy_runs"], 30)
        self.assertEqual(manifest["maximum_fits"], 480)
        self.assertEqual(manifest["maximum_matrix_provider_calls"], 30)
        self.assertEqual(manifest["maximum_readiness_provider_calls"], 1)
        self.assertEqual(manifest["actual_fits"], 0)
        self.assertEqual(manifest["actual_provider_calls"], 0)
        self.assertEqual(manifest["provider_readiness"], "not_checked")
        validate_pilot_manifest(manifest)

    def test_partition_counts_and_duplicate_preparation(self):
        for name, evidence in self.manifest["datasets"].items():
            self.assertEqual(
                evidence["development"]["rows"] + evidence["reserved"]["rows"],
                evidence["prepared"]["rows"],
            )
            self.assertEqual(
                evidence["preparation"]["duplicate_policy"], "unique_features"
            )
            partitions = set()
            for case in self.manifest["cases"]:
                if case["dataset"] != name:
                    continue
                fp = case["plan"]["fingerprints"]
                self.assertEqual(
                    fp["train"]["rows"] + fp["validation"]["rows"],
                    fp["development"]["rows"],
                )
                partitions.add(
                    case["plan"]["context"]["dataset"]["partitions_sha256"]
                )
            self.assertEqual(len(partitions), 5)
        self.assertGreater(
            self.manifest["datasets"]["iris"]["preparation"]
            ["removed_feature_duplicates"],
            0,
        )

    def test_rehashed_false_execution_is_rejected(self):
        changed = deepcopy(self.manifest)
        changed["actual_fits"] = 1
        self.rehash(changed)
        with self.assertRaises(ValueError):
            validate_pilot_manifest(changed)

    def test_rehashed_changed_case_budget_is_rejected(self):
        changed = deepcopy(self.manifest)
        plan = changed["cases"][0]["plan"]
        plan["search_options"]["max_evaluations"] = 17
        plan.pop("plan_sha256")
        plan["plan_sha256"] = memory_record_hash(plan)
        self.rehash(changed)
        with self.assertRaises(ValueError):
            validate_pilot_manifest(changed)

    def test_rehashed_different_runtime_is_rejected(self):
        changed = deepcopy(self.manifest)
        plan = changed["cases"][0]["plan"]
        plan["context"]["environment"] = {"different": True}
        plan.pop("plan_sha256")
        plan["plan_sha256"] = memory_record_hash(plan)
        self.rehash(changed)
        with self.assertRaises(ValueError):
            validate_pilot_manifest(changed)

    def test_existing_directory_is_never_replaced(self):
        with tempfile.TemporaryDirectory() as root:
            target = Path(root) / "pilot"
            path = save_pilot_manifest(self.manifest, target)
            before = path.read_bytes()
            with self.assertRaises(FileExistsError):
                save_pilot_manifest(self.manifest, target)
            self.assertEqual(path.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
