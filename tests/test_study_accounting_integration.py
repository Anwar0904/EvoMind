from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from backend.evaluation.study_ledger import StudyLedger
from scripts import benchmark_llm_search_ablation as benchmark


class StudyAccountingIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.original_directory = Path.cwd()
        os.chdir(self.temporary.name)
        self.addCleanup(self.temporary.cleanup)
        self.addCleanup(os.chdir, self.original_directory)

        self.root = Path(self.temporary.name) / "ledger"
        self.args = benchmark.parse_args([
            "--datasets", "iris", "--seeds", "17", "23",
            "--max-evaluations", "2",
            "--total-max-evaluations", "12",
            "--max-llm-calls", "1", "--total-max-llm-calls", "2",
            "--model", "qwen2.5:3b",
            "--study-ledger", str(self.root), "--study-batch", "iris",
        ])
        self.provenance = {
            "code_commit": "fixture-commit",
            "working_tree_dirty": False,
            "git_metadata_status": "available",
            "dependency_file": "requirements-ai.txt",
            "dependency_file_sha256": "fixture-dependencies",
        }
        self.protocol = Path(
            "research/experiments/llm_guidance_development_protocol_v1.md"
        )
        self.readiness = Path(
            "artifacts/evaluations/llm_readiness/"
            "development_protocol_v1_context.json"
        )
        self.protocol.parent.mkdir(parents=True)
        self.protocol.write_text("fixture protocol", encoding="utf-8")
        self.readiness.parent.mkdir(parents=True)
        self.readiness.write_text(
            json.dumps({"status": "verified", "actual_fits": 0}),
            encoding="utf-8",
        )
        self.manifest = {
            "schema_version": "1.0",
            "study_id": "fixture",
            "configuration": {
                "benchmark_controls": benchmark.study_benchmark_controls(self.args),
                "code_provenance": deepcopy(self.provenance),
                "protocol_sha256": self.digest(self.protocol),
                "readiness_sha256": self.digest(self.readiness),
                "provider_runtime": {"fixture": "runtime"},
                "datasets": {"iris": {"fixture": "dataset"}},
            },
            "batches": [{"key": "iris", "fits": 12, "calls": 2}],
            "total_fit_cap": 12,
            "total_call_cap": 2,
        }
        StudyLedger.create(self.root, self.manifest)
        self.provenance_patch = patch(
            "backend.experiments.provenance.collect_code_provenance",
            return_value=deepcopy(self.provenance),
        )
        self.provenance_mock = self.provenance_patch.start()
        self.addCleanup(self.provenance_patch.stop)
        runtime_patch = patch(
            "backend.evaluation.study_inputs.collect_study_runtime",
            return_value={"fixture": "runtime"},
        )
        self.runtime_mock = runtime_patch.start()
        self.addCleanup(runtime_patch.stop)
        dataset_patch = patch(
            "backend.evaluation.study_inputs.collect_study_dataset",
            return_value={"fixture": "dataset"},
        )
        self.dataset_mock = dataset_patch.start()
        self.addCleanup(dataset_patch.stop)

    @staticmethod
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def report(self, args):
        destination = Path(args._study_output_directory)
        destination.mkdir(parents=True, exist_ok=False)
        report = {
            "cases": [
                {"dataset": "iris", "joint_seed": seed}
                for seed in (17, 23)
            ],
            "actual_fit_evaluations": 9,
            "actual_model_calls": 1,
        }
        benchmark.save_json(destination / "summary.json", report)
        return report

    def outcome(self):
        paths = list(self.root.glob("*.outcome.json"))
        self.assertEqual(len(paths), 1)
        return json.loads(paths[0].read_text(encoding="utf-8"))

    def assert_no_reservation(self):
        self.assertEqual(list(self.root.glob("*.reservation.json")), [])

    def test_completed_batch_is_saved_and_repeat_starts_no_work(self):
        with patch.object(benchmark, "_run_benchmark", side_effect=self.report) as run:
            report = benchmark.run_benchmark(self.args)
            with self.assertRaisesRegex(ValueError, "outcome already exists"):
                benchmark.run_benchmark(self.args)
        self.assertEqual(run.call_count, 1)
        self.assertEqual(report["actual_fit_evaluations"], 9)
        outcome = self.outcome()
        self.assertEqual(outcome["status"], "completed")
        self.assertEqual(outcome["reserved_fits"], 12)
        self.assertEqual(outcome["actual_calls"], 1)
        self.assertTrue(Path(outcome["evidence"]["summary_path"]).is_file())
        self.assertFalse(hasattr(self.args, "_study_output_directory"))

    def test_failed_batch_keeps_reservation_and_blocks_repeat(self):
        with patch.object(
            benchmark, "_run_benchmark", side_effect=TimeoutError,
        ) as run:
            with self.assertRaises(TimeoutError):
                benchmark.run_benchmark(self.args)
            with self.assertRaises(ValueError):
                benchmark.run_benchmark(self.args)
        self.assertEqual(run.call_count, 1)
        outcome = self.outcome()
        self.assertEqual(outcome["status"], "failed")
        self.assertIsNone(outcome["actual_fits"])
        self.assertIsNone(outcome["actual_calls"])
        self.assertEqual(outcome["evidence"]["error_type"], "TimeoutError")

    def test_keyboard_interrupt_keeps_reservation(self):
        with patch.object(
            benchmark, "_run_benchmark", side_effect=KeyboardInterrupt,
        ):
            with self.assertRaises(KeyboardInterrupt):
                benchmark.run_benchmark(self.args)
        self.assertEqual(self.outcome()["status"], "failed")
        with self.assertRaises(ValueError):
            benchmark.run_benchmark(self.args)

    def test_changed_controls_start_no_work_and_create_no_claim(self):
        self.args.max_evaluations = 3
        with patch.object(benchmark, "_run_benchmark") as run:
            with self.assertRaisesRegex(ValueError, "controls differ"):
                benchmark.run_benchmark(self.args)
        run.assert_not_called()
        self.assert_no_reservation()

    def test_changed_or_dirty_provenance_starts_no_work(self):
        for change in (
            {"working_tree_dirty": True},
            {"code_commit": "different"},
            {"dependency_file_sha256": "different"},
            {"git_metadata_status": "unavailable"},
        ):
            with self.subTest(change=change):
                self.provenance_mock.return_value = {
                    **self.provenance, **change,
                }
                with patch.object(benchmark, "_run_benchmark") as run:
                    with self.assertRaisesRegex(ValueError, "provenance differs"):
                        benchmark.run_benchmark(self.args)
                run.assert_not_called()
                self.assert_no_reservation()

    def test_changed_protocol_or_readiness_starts_no_work(self):
        for path in (self.protocol, self.readiness):
            original = path.read_bytes()
            try:
                path.write_bytes(original + b"\n")
                with patch.object(benchmark, "_run_benchmark") as run:
                    with self.assertRaisesRegex(ValueError, "evidence changed"):
                        benchmark.run_benchmark(self.args)
                run.assert_not_called()
                self.assert_no_reservation()
            finally:
                path.write_bytes(original)

    def test_wrong_dataset_or_caps_start_no_work(self):
        for field, value in (
            ("datasets", ["wine"]),
            ("planned_fit_cap", 11),
            ("planned_call_cap", 1),
            ("total_max_evaluations", 11),
        ):
            args = deepcopy(self.args)
            setattr(args, field, value)
            with self.subTest(field=field):
                with patch.object(benchmark, "_run_benchmark") as run:
                    with self.assertRaises(ValueError):
                        benchmark.run_benchmark(args)
                run.assert_not_called()
                self.assert_no_reservation()

    def test_wrong_case_identities_leave_failed_outcome(self):
        def wrong_report(args):
            report = self.report(args)
            report["cases"][1]["joint_seed"] = 17
            return report

        with patch.object(benchmark, "_run_benchmark", side_effect=wrong_report):
            with self.assertRaisesRegex(ValueError, "case identities"):
                benchmark.run_benchmark(self.args)
        self.assertEqual(self.outcome()["status"], "failed")

    def test_overreported_usage_leaves_failed_outcome(self):
        def wrong_report(args):
            report = self.report(args)
            report["actual_model_calls"] = 3
            return report

        with patch.object(benchmark, "_run_benchmark", side_effect=wrong_report):
            with self.assertRaisesRegex(ValueError, "exceeds"):
                benchmark.run_benchmark(self.args)
        self.assertEqual(self.outcome()["status"], "failed")

    def test_changed_runtime_starts_no_batch_and_creates_no_claim(self):
        self.runtime_mock.return_value = {"fixture": "different"}
        with patch.object(benchmark, "_run_benchmark") as run:
            with self.assertRaisesRegex(ValueError, "runtime differs"):
                benchmark.run_benchmark(self.args)
        run.assert_not_called()
        self.dataset_mock.assert_not_called()
        self.assert_no_reservation()

    def test_changed_dataset_starts_no_batch_and_creates_no_claim(self):
        self.dataset_mock.return_value = {"fixture": "different"}
        with patch.object(benchmark, "_run_benchmark") as run:
            with self.assertRaisesRegex(ValueError, "partitions differ"):
                benchmark.run_benchmark(self.args)
        run.assert_not_called()
        self.assert_no_reservation()

    def test_existing_claim_starts_no_metadata_or_dataset_work(self):
        StudyLedger(self.root).reserve("iris")
        with patch.object(benchmark, "_run_benchmark") as run:
            with self.assertRaises(FileExistsError):
                benchmark.run_benchmark(self.args)
        run.assert_not_called()
        self.runtime_mock.assert_not_called()
        self.dataset_mock.assert_not_called()

    def test_concurrent_commands_start_only_one_batch(self):
        def attempt(_):
            try:
                benchmark.run_benchmark(deepcopy(self.args))
                return True
            except (ValueError, FileExistsError):
                return False

        with patch.object(benchmark, "_run_benchmark", side_effect=self.report) as run:
            with ThreadPoolExecutor(max_workers=4) as pool:
                results = list(pool.map(attempt, range(4)))
        self.assertEqual(sum(results), 1)
        self.assertEqual(run.call_count, 1)
        self.assertEqual(self.outcome()["status"], "completed")


if __name__ == "__main__":
    unittest.main()
