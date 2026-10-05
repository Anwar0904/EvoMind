from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from backend.evaluation.study_ledger import StudyLedger
from backend.evaluation.study_reporting import build_study_report
from backend.evolution.lineage import pipeline_id

ROOT = Path(__file__).resolve().parents[1]


class StudyReportingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / "ledger"
        self.ledger = StudyLedger.create(self.root, {
            "schema_version": "1.0",
            "study_id": "reporting-fixture",
            "configuration": {"benchmark_controls": {
                "seeds": [101, 103],
                "max_evaluations": 2,
                "max_llm_calls": 1,
            }},
            "batches": [
                {"key": name, "fits": 12, "calls": 2}
                for name in ("iris", "wine")
            ],
            "total_fit_cap": 24,
            "total_call_cap": 4,
        })
        self.pipeline = json.loads(
            (ROOT / "contracts/examples/pipeline.v1.json").read_text(
                encoding="utf-8"
            )
        )

    def save(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(value, allow_nan=False), encoding="utf-8"
        )

    def case(self, seed):
        pipeline = deepcopy(self.pipeline)
        measured = {
            "pipeline": pipeline,
            "metrics": {"accuracy": 0.8, "f1_macro": 0.8},
            "converged": True, "warnings": [],
        }
        guided = {
            "best_pipeline": deepcopy(pipeline),
            "total_evaluations": 1,
            "history": [{
                "generation": 1,
                "parents": [deepcopy(pipeline)],
                "candidate_pipelines": [deepcopy(pipeline)],
                "llm_attempts": [],
                "lineage": [{
                    "operator": "retained", "status": "included",
                    "parent_indices": [0],
                    "parent_ids": [pipeline_id(pipeline)],
                    "child_id": pipeline_id(pipeline),
                }],
                "population": {"ranked": [measured], "failures": []},
                "new_evaluations": 1, "total_evaluations": 1,
            }],
        }
        return {
            "dataset": "iris", "joint_seed": seed,
            "strategies": {
                "random": {"total_evaluations": 1},
                "mutation_only": {"total_evaluations": 1},
                "llm_guided": guided,
            },
            "best_f1_macro": {
                "random": 0.7, "mutation_only": 0.8, "llm_guided": 0.8,
            },
            "llm": {"actual_model_calls": 0, "calls": []},
        }

    def claim(self):
        claim = self.ledger.reserve("iris")
        destination = self.root / "results" / claim["reservation_id"]
        return claim, destination

    def complete(self):
        claim, destination = self.claim()
        cases = [self.case(seed) for seed in (101, 103)]
        for case in cases:
            self.save(
                destination / f"iris-seed-{case['joint_seed']}.json", case
            )
        self.save(destination / "summary.json", {
            "cases": cases,
            "actual_fit_evaluations": 6,
            "actual_model_calls": 0,
        })
        self.ledger.record_outcome(
            claim, status="completed", actual_fits=6, actual_calls=0
        )
        return destination

    def test_unstarted_study_lists_every_case_without_zero_scores(self):
        report = build_study_report(self.root)
        self.assertEqual(len(report["cases"]), 4)
        self.assertEqual(report["reserved_fits"], 0)
        self.assertEqual(report["actual_fits"], 0)
        for summary in report["summaries"]:
            self.assertEqual(summary["planned_runs"], 2)
            self.assertEqual(summary["paired_runs"], 0)
            self.assertEqual(summary["excluded_runs"], 2)
            self.assertIsNone(summary["mean_llm_minus_baseline"])

    def test_completed_batch_keeps_unstarted_dataset_visible(self):
        self.complete()
        report = build_study_report(self.root)
        self.assertEqual(report["reserved_fits"], 12)
        self.assertEqual(report["actual_fits"], 6)
        self.assertEqual(report["batches"][0]["status"], "completed")
        self.assertEqual(report["batches"][1]["status"], "not_started")
        summary = report["summaries"][0]
        self.assertEqual(summary["baseline"], "mutation_only")
        self.assertEqual(summary["paired_runs"], 2)
        self.assertEqual(summary["ties"], 2)
        self.assertEqual(summary["sample_std_delta"], 0)
        self.assertEqual(report["summaries"][2]["excluded_runs"], 2)

    def test_failed_partial_batch_keeps_cases_and_unknown_usage(self):
        claim, destination = self.claim()
        self.save(destination / "iris-seed-101.json", self.case(101))
        self.ledger.record_outcome(claim, status="failed")
        report = build_study_report(self.root)
        batch = report["batches"][0]
        self.assertEqual(batch["reserved_fits"], 12)
        self.assertEqual(batch["saved_cases"], 1)
        self.assertEqual(batch["missing_cases"], 1)
        self.assertEqual(report["recorded_case_fits"], 3)
        self.assertIsNone(report["actual_fits"])
        self.assertIsNone(report["actual_calls"])
        self.assertEqual(report["summaries"][0]["paired_runs"], 1)
        self.assertEqual(report["summaries"][0]["excluded_runs"], 1)
        self.assertIsNone(report["summaries"][0]["sample_std_delta"])

    def test_claim_without_outcome_is_explicit_and_never_refunded(self):
        self.claim()
        report = build_study_report(self.root)
        self.assertEqual(
            report["batches"][0]["status"], "reserved_without_outcome"
        )
        self.assertEqual(report["reserved_fits"], 12)
        self.assertIsNone(report["actual_fits"])
        self.assertEqual(report["recorded_case_fits"], 0)

    def test_completed_batch_missing_case_or_summary_is_rejected(self):
        destination = self.complete()
        (destination / "iris-seed-103.json").unlink()
        with self.assertRaisesRegex(ValueError, "missing a planned case"):
            build_study_report(self.root)
        self.save(destination / "iris-seed-103.json", self.case(103))
        (destination / "summary.json").unlink()
        with self.assertRaisesRegex(ValueError, "missing its summary"):
            build_study_report(self.root)

    def test_summary_mismatch_is_rejected(self):
        destination = self.complete()
        path = destination / "summary.json"
        summary = json.loads(path.read_text(encoding="utf-8"))
        summary["actual_fit_evaluations"] = 5
        self.save(path, summary)
        with self.assertRaisesRegex(ValueError, "Summary usage"):
            build_study_report(self.root)

    def test_changed_case_identity_and_unplanned_artifact_are_rejected(self):
        claim, destination = self.claim()
        case = self.case(103)
        self.save(destination / "iris-seed-101.json", case)
        with self.assertRaisesRegex(ValueError, "identity"):
            build_study_report(self.root)
        self.save(destination / "iris-seed-101.json", self.case(101))
        self.save(destination / "iris-seed-999.json", self.case(999))
        with self.assertRaisesRegex(ValueError, "unplanned"):
            build_study_report(self.root)

    def test_outcome_without_claim_and_changed_claim_are_rejected(self):
        claim, destination = self.claim()
        self.ledger.record_outcome(claim, status="failed")
        path = self.ledger._path("iris", "reservation")
        original = path.read_bytes()
        path.unlink()
        with self.assertRaisesRegex(ValueError, "without its reservation"):
            build_study_report(self.root)
        path.write_bytes(original)
        claim["manifest_sha256"] = "changed"
        self.save(path, claim)
        with self.assertRaisesRegex(ValueError, "frozen plan"):
            build_study_report(self.root)

    def test_reporting_preserves_source_bytes_and_is_deterministic(self):
        self.complete()
        before = {
            path: path.read_bytes() for path in self.root.rglob("*.json")
        }
        first = build_study_report(self.root)
        self.assertEqual(first, build_study_report(self.root))
        after = {
            path: path.read_bytes() for path in self.root.rglob("*.json")
        }
        self.assertEqual(before, after)
        first["cases"][0]["report"]["scores"]["random"] = 0
        self.assertEqual(
            build_study_report(self.root)["cases"][0]["report"]["scores"]["random"],
            0.7,
        )

    def test_changed_artifact_during_reporting_is_rejected(self):
        claim, destination = self.claim()
        path = destination / "iris-seed-101.json"
        self.save(path, self.case(101))
        from backend.evaluation import study_reporting
        original_builder = study_reporting.build_study_case_report

        def change_after_read(case):
            result = original_builder(case)
            changed = deepcopy(case)
            changed["best_f1_macro"]["random"] = 0.6
            self.save(path, changed)
            return result

        with patch.object(
            study_reporting, "build_study_case_report",
            side_effect=change_after_read,
        ):
            with self.assertRaisesRegex(ValueError, "changed during reporting"):
                build_study_report(self.root)


if __name__ == "__main__":
    unittest.main()
