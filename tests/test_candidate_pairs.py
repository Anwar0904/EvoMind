from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
import pandas as pd

from backend.evaluation.candidate_pairs import (
    build_candidate_pair_plan, run_candidate_pair,
)
from backend.evolution.search_space import classification_search_space
from backend.evolution.candidate_records import load_candidate_search_record


class CandidatePairTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        reference = json.loads(
            (root / "contracts/examples/pipeline.v1.json").read_text()
        )
        reference["model"]["hyperparameters"].update(C=1.0, max_iter=5000)
        cls.space = classification_search_space(reference)

    def setUp(self):
        self.X = pd.DataFrame({"x": list(range(20))})
        self.y = pd.Series([0, 1] * 10, name="target")
        self.provider = {"name": "mock", "model": "mock", "settings": {}}
        self.code = {
            "git_metadata_status": "available",
            "working_tree_dirty": False,
            "code_commit": "c" * 40,
        }
        for target, value in (
            ("current_search_environment", {"fixture": True}),
            ("collect_code_provenance", self.code),
        ):
            handle = patch(
                "backend.evolution.candidate_records." + target,
                side_effect=lambda value=value: deepcopy(value),
            )
            handle.start()
            self.addCleanup(handle.stop)

        self.client = Mock()

        def choose(prompt, *, schema, timeout_seconds):
            data = json.loads(prompt.split("\n", 1)[1])
            return json.dumps({
                "pool_sha256": data["pool_sha256"],
                "candidate_id": data["candidates"][0]["candidate_id"],
            })

        self.client.generate.side_effect = choose
        self.fits = []

        def evaluate(pipelines, X, y, **options):
            self.fits.append({
                "data": X.copy(), "labels": y.copy(),
                "options": deepcopy(options),
            })
            return {
                "ranked": [
                    {
                        "pipeline": deepcopy(p),
                        "metrics": {"f1_macro": .5},
                        "converged": True,
                        "warnings": [],
                    }
                    for p in pipelines
                ],
                "failures": [],
                "attempted_evaluations": len(pipelines),
            }

        handle = patch(
            "backend.evolution.candidate_search.evaluate_population",
            side_effect=evaluate,
        )
        handle.start()
        self.addCleanup(handle.stop)

    def plan(self, **options):
        return build_candidate_pair_plan(
            self.X, self.y, self.space,
            dataset_version_id="synthetic-only", provider=self.provider,
            numeric_columns=["x"], categorical_columns=[],
            max_evaluations=12, max_generations=4, **options,
        )

    def test_plan_preparation_has_no_fits_or_calls(self):
        plan = self.plan()
        self.assertEqual(self.fits, [])
        self.client.generate.assert_not_called()
        self.assertEqual(plan["maximum_fits"], 24)
        self.assertEqual(plan["maximum_provider_calls"], 2)
        self.assertNotEqual(
            plan["fingerprints"]["train"],
            plan["fingerprints"]["validation"],
        )

    def test_pair_links_records_and_uses_identical_development_data(self):
        plan = self.plan()
        with tempfile.TemporaryDirectory() as root:
            summary = run_candidate_pair(
                plan, self.X, self.y, client=self.client, output_root=root
            )
            self.assertLessEqual(summary["actual_fits"], 24)
            self.assertEqual(
                summary["actual_provider_calls"],
                self.client.generate.call_count,
            )
            self.assertEqual(summary["llm_minus_random"], 0)
            case = Path(root) / plan["plan_sha256"]
            self.assertEqual(
                json.loads((case / "summary.json").read_text()), summary
            )
            for arm, digest in summary["arm_records"].items():
                record = load_candidate_search_record(case / "records", digest)
                self.assertEqual(record["context"]["protocol"]["arm"], arm)
                self.assertEqual(
                    record["context"]["dataset"], plan["context"]["dataset"]
                )
                if arm == "random_selector":
                    self.assertEqual(record["result"]["model_calls"], 0)
            for fit in self.fits:
                pd.testing.assert_frame_equal(fit["data"], self.X)
                pd.testing.assert_series_equal(fit["labels"], self.y)
                self.assertEqual(fit["options"]["random_seed"], 42)
                self.assertEqual(fit["options"]["validation_fraction"], .2)

    def test_modified_data_starts_no_execution(self):
        plan = self.plan()
        changed = self.X.copy()
        changed.loc[0, "x"] = 999
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(ValueError):
                run_candidate_pair(
                    plan, changed, self.y, client=self.client, output_root=root
                )
            self.assertEqual(list(Path(root).iterdir()), [])
        self.assertEqual(self.fits, [])
        self.client.generate.assert_not_called()

    def test_changed_plan_hash_starts_no_execution(self):
        plan = self.plan()
        plan["search_options"]["max_evaluations"] = 99
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(ValueError):
                run_candidate_pair(
                    plan, self.X, self.y, client=self.client, output_root=root
                )
        self.assertEqual(self.fits, [])

    def test_existing_case_cannot_be_reexecuted(self):
        plan = self.plan()
        with tempfile.TemporaryDirectory() as root:
            run_candidate_pair(
                plan, self.X, self.y, client=self.client, output_root=root
            )
            count = len(self.fits)
            with self.assertRaises(FileExistsError):
                run_candidate_pair(
                    plan, self.X, self.y, client=self.client, output_root=root
                )
            self.assertEqual(len(self.fits), count)

    def test_dirty_or_changed_code_starts_no_execution(self):
        plan = self.plan()
        self.code["working_tree_dirty"] = True
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(ValueError):
                run_candidate_pair(
                    plan, self.X, self.y, client=self.client, output_root=root
                )
        self.assertEqual(self.fits, [])

    def test_bad_columns_and_unknown_controls_are_rejected(self):
        for options in ({"numeric_columns": []}, {"surprise": 1}):
            if "numeric_columns" in options:
                arguments = dict(
                    dataset_version_id="mock", provider=self.provider,
                    categorical_columns=[], **options,
                )
            else:
                arguments = dict(
                    dataset_version_id="mock", provider=self.provider,
                    numeric_columns=["x"], categorical_columns=[], **options,
                )
            with self.assertRaises(ValueError):
                build_candidate_pair_plan(
                    self.X, self.y, self.space, **arguments
                )

    def test_reversed_arm_order_is_supported(self):
        plan = self.plan(arm_order=("llm_guided", "random_selector"))
        with tempfile.TemporaryDirectory() as root:
            summary = run_candidate_pair(
                plan, self.X, self.y, client=self.client, output_root=root
            )
            self.assertEqual(
                set(summary["arm_records"]),
                {"llm_guided", "random_selector"},
            )

    def test_no_eligible_winner_is_retained_without_a_score(self):
        plan = self.plan()

        def fail(pipelines, X, y, **options):
            return {
                "ranked": [],
                "failures": [
                    {"pipeline": deepcopy(p), "error": "mock"}
                    for p in pipelines
                ],
                "attempted_evaluations": len(pipelines),
            }

        with tempfile.TemporaryDirectory() as root, patch(
            "backend.evolution.candidate_search.evaluate_population",
            side_effect=fail,
        ):
            summary = run_candidate_pair(
                plan, self.X, self.y, client=self.client, output_root=root
            )
            self.assertTrue(all(
                score is None
                for score in summary["best_validation_macro_f1"].values()
            ))
            self.assertIsNone(summary["llm_minus_random"])
            self.assertGreater(summary["actual_fits"], 0)

    def test_failure_keeps_first_record_without_completion_marker(self):
        plan = self.plan()
        with tempfile.TemporaryDirectory() as root, patch(
            "backend.evaluation.candidate_pairs.run_candidate_selection_search",
            side_effect=RuntimeError("mock failure"),
        ):
            with self.assertRaises(RuntimeError):
                run_candidate_pair(
                    plan, self.X, self.y, client=self.client, output_root=root
                )
            case = Path(root) / plan["plan_sha256"]
            self.assertTrue((case / "plan.json").is_file())
            self.assertEqual(
                len(list((case / "records").glob("*.json"))), 1
            )
            self.assertFalse((case / "summary.json").exists())


if __name__ == "__main__":
    unittest.main()
