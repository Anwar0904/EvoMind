from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from backend.evaluation.study_inputs import collect_study_dataset
from scripts import initialize_llm_guidance_study as initializer


class StudyInitializationTests(unittest.TestCase):
    def setUp(self):
        reference = Path("contracts/examples/pipeline.v1.json").read_bytes()
        self.temporary = tempfile.TemporaryDirectory()
        self.original_directory = Path.cwd()
        os.chdir(self.temporary.name)
        self.addCleanup(self.temporary.cleanup)
        self.addCleanup(os.chdir, self.original_directory)

        example = Path("contracts/examples/pipeline.v1.json")
        example.parent.mkdir(parents=True)
        example.write_bytes(reference)
        self.root = Path(self.temporary.name) / "ledger"
        self.provenance = {
            "code_commit": "fixture",
            "working_tree_dirty": False,
            "git_metadata_status": "available",
            "dependency_file": "requirements-ai.txt",
            "dependency_file_sha256": "fixture-dependencies",
        }
        self.runtime = {
            "template_sha256": "fixture-template",
            "system_sha256": hashlib.sha256(
                b"You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
            ).hexdigest(),
            "model_identity": {"digest": "a" * 64},
            "environment": {"fixture": "environment"},
        }
        self.readiness = {
            "status": "verified",
            "actual_fits": 0,
            "generation_call_allowance_consumed": 1,
            "expected_input_tokens": 4139,
            "template_sha256": "fixture-template",
            "request": {"options": {"num_ctx": 8192, "num_predict": 1}},
            "provider_result": {
                "prompt_eval_count": 4139,
                "eval_count": 1,
                "done": True,
            },
        }
        initializer.PROTOCOL_PATH.parent.mkdir(parents=True)
        initializer.PROTOCOL_PATH.write_text(
            "num_ctx=8192\n## Context amendment v1\n", encoding="utf-8",
        )
        initializer.READINESS_PATH.parent.mkdir(parents=True)
        self.write_readiness()
        patches = [
            patch.object(
                initializer, "collect_code_provenance",
                return_value=deepcopy(self.provenance),
            ),
            patch.object(
                initializer, "collect_study_runtime",
                return_value=deepcopy(self.runtime),
            ),
            patch.object(
                initializer, "collect_study_dataset",
                side_effect=lambda args, name: {"fixture_dataset": name},
            ),
        ]
        self.provenance_mock, self.runtime_mock, self.dataset_mock = [
            item.start() for item in patches
        ]
        for item in patches:
            self.addCleanup(item.stop)

    def write_readiness(self):
        initializer.READINESS_PATH.write_text(
            json.dumps(self.readiness), encoding="utf-8",
        )

    def assert_no_manifest(self):
        self.assertFalse((self.root / "manifest.json").exists())

    def test_initialization_freezes_matrix_and_starts_no_generation(self):
        ledger = initializer.initialize_study(self.root)
        manifest = ledger.manifest
        self.assertEqual(manifest["total_fit_cap"], 720)
        self.assertEqual(manifest["total_call_cap"], 30)
        self.assertEqual(
            manifest["batches"],
            [{"key": name, "fits": 240, "calls": 10}
             for name in initializer.DATASETS],
        )
        configuration = manifest["configuration"]
        self.assertEqual(configuration["provider_runtime"], self.runtime)
        self.assertEqual(configuration["code_provenance"], self.provenance)
        controls = configuration["benchmark_controls"]
        self.assertEqual(controls["seeds"], list(initializer.SEEDS))
        self.assertEqual(controls["generation_options"]["num_ctx"], 8192)
        self.assertEqual(controls["max_evaluations"], 16)
        self.assertEqual(controls["max_llm_calls"], 2)
        self.assertEqual(self.dataset_mock.call_count, 3)
        self.runtime_mock.assert_called_once()
        self.assertEqual(list(self.root.glob("*.reservation.json")), [])

    def test_existing_manifest_starts_no_metadata_or_dataset_work(self):
        initializer.initialize_study(self.root)
        self.runtime_mock.reset_mock()
        self.dataset_mock.reset_mock()
        with self.assertRaises(FileExistsError):
            initializer.initialize_study(self.root)
        self.runtime_mock.assert_not_called()
        self.dataset_mock.assert_not_called()

    def test_dirty_checkout_starts_no_metadata_or_dataset_work(self):
        self.provenance_mock.return_value = {
            **self.provenance, "working_tree_dirty": True,
        }
        with self.assertRaisesRegex(ValueError, "clean"):
            initializer.initialize_study(self.root)
        self.runtime_mock.assert_not_called()
        self.dataset_mock.assert_not_called()
        self.assert_no_manifest()

    def test_missing_context_amendment_creates_no_manifest(self):
        initializer.PROTOCOL_PATH.write_text("old protocol", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "amendment"):
            initializer.initialize_study(self.root)
        self.runtime_mock.assert_not_called()
        self.assert_no_manifest()

    def test_invalid_readiness_blocks_initialization(self):
        original = deepcopy(self.readiness)
        for field, value in (
            ("status", "inconclusive"),
            ("actual_fits", 1),
            ("generation_call_allowance_consumed", 2),
            ("expected_input_tokens", 4096),
        ):
            with self.subTest(field=field):
                self.readiness = {**deepcopy(original), field: value}
                self.write_readiness()
                with self.assertRaisesRegex(ValueError, "readiness"):
                    initializer.initialize_study(self.root)
                self.assert_no_manifest()
        self.runtime_mock.assert_not_called()

    def test_changed_template_creates_no_manifest(self):
        self.runtime_mock.return_value = {
            **self.runtime, "template_sha256": "different",
        }
        with self.assertRaisesRegex(ValueError, "template differs"):
            initializer.initialize_study(self.root)
        self.dataset_mock.assert_not_called()
        self.assert_no_manifest()

    def test_previous_planned_case_blocks_initialization(self):
        prior = Path(
            "artifacts/evaluations/multidataset_llm_ablations/"
            "prior/iris-seed-101.json"
        )
        prior.parent.mkdir(parents=True)
        prior.write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "existing benchmark case"):
            initializer.initialize_study(self.root)
        self.runtime_mock.assert_not_called()
        self.assert_no_manifest()

    def test_dataset_review_failure_creates_no_manifest(self):
        self.dataset_mock.side_effect = ValueError("Dataset requires review.")
        with self.assertRaisesRegex(ValueError, "requires review"):
            initializer.initialize_study(self.root)
        self.assert_no_manifest()

    def test_real_iris_evidence_is_deterministic_and_seed_sensitive(self):
        args = initializer.development_study_args("iris")
        args.seeds = [101, 103]
        first = collect_study_dataset(args, "iris")
        second = collect_study_dataset(args, "iris")
        self.assertEqual(first, second)
        self.assertEqual(first["source"]["rows"], 150)
        self.assertEqual(first["prepared"]["rows"], 149)
        self.assertEqual(first["preparation"]["removed_feature_duplicates"], 1)
        self.assertEqual(first["development"]["rows"], 119)
        self.assertEqual(first["reserved"]["rows"], 30)
        self.assertEqual(first["partitions"]["101"]["train"]["rows"], 95)
        self.assertEqual(first["partitions"]["101"]["validation"]["rows"], 24)

        args.seeds = [107, 109]
        changed = collect_study_dataset(args, "iris")
        self.assertEqual(changed["source"], first["source"])
        self.assertEqual(changed["prepared"], first["prepared"])
        self.assertEqual(changed["development"], first["development"])
        self.assertNotEqual(changed["partitions"], first["partitions"])
        self.assertEqual(
            changed["shared_search_space_sha256"],
            first["shared_search_space_sha256"],
        )


if __name__ == "__main__":
    unittest.main()
