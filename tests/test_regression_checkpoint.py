import json
import multiprocessing as mp
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from backend.evolution.regression_checkpoint import checkpoint_session, digest, implementation
from backend.evolution.regression_search import run_csv_regression_search
from backend.evaluation.regression_final import _validate
from backend.ml.regression import candidates

GOOD = {"status": "completed", "metrics": {"rmse": 1., "mae": .8, "r2": .9},
        "warning_categories": []}


class Client:
    def generate(self, *args, **kwargs):
        return '{"candidate_index": 0}'


def hard_exit(path, checkpoint):
    def crash(*args):
        os._exit(23)
    with patch("backend.evolution.regression_search._evaluate", side_effect=crash):
        run_csv_regression_search(path, target_column="y", numeric_columns=["x"],
                                  checkpoint_path=checkpoint, max_evaluations=3,
                                  timeout_seconds=2, search_timeout_seconds=30)


class RegressionCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.csv = Path(self.temp.name) / "data.csv"
        self.csv.write_text("x,cat,y\n" + "".join(
            f"{i},g{i%3},{i*2 + (i%7)*.4}\n" for i in range(60)))
        self.cp = Path(self.temp.name) / "search.json"

    def search(self, **options):
        settings = dict(target_column="y", numeric_columns=["x"], max_evaluations=15)
        settings.update(options)
        return run_csv_regression_search(self.csv, **settings)

    def state(self):
        return json.loads(self.cp.read_text())["payload"]["state"]

    def change(self, callback):
        value = json.loads(self.cp.read_text())
        callback(value["payload"])
        value["sha256"] = digest(value["payload"])
        self.cp.write_text(json.dumps(value))

    def test_pause_resume_preserves_random_and_mutation_sequence(self):
        for strategy in ("random", "mutation_only"):
            cp = self.cp.with_name(strategy + ".json")
            with patch("backend.evolution.regression_search._evaluate", return_value=GOOD) as fit:
                expected = self.search(strategy=strategy)
                paused = self.search(strategy=strategy, checkpoint_path=cp, pause_after_evaluations=8)
                self.assertEqual(paused["status"], "paused")
                with self.assertRaises(ValueError):
                    _validate(paused)
                resumed = self.search(strategy=strategy, checkpoint_path=cp, resume=True,
                                      pause_after_evaluations=2)
                self.assertEqual(resumed["actual_fit_evaluations"], 10)
                fit.reset_mock()
                final = self.search(strategy=strategy, checkpoint_path=cp, resume=True)
                self.assertEqual(fit.call_count, 5)
                self.assertEqual(final, expected)
                self.assertEqual(_validate(final), final)
                fit.reset_mock()
                self.assertEqual(self.search(strategy=strategy, checkpoint_path=cp, resume=True), final)
                fit.assert_not_called()

    def test_guided_resume_keeps_accepted_selection_and_call_cap(self):
        options = dict(strategy="llm_guided", llm_client=Client(),
                       provider_identity={"provider": "fake", "model": "test"})
        with patch("backend.evolution.regression_search._evaluate", return_value=GOOD), patch(
                "backend.ai.regression_guidance.select_candidate",
                return_value={"status": "accepted", "candidate_index": 0, "model_calls": 1}) as call:
            expected = self.search(**options)
            self.search(**options, checkpoint_path=self.cp, pause_after_evaluations=8)
            call.reset_mock()
            final = self.search(**options, checkpoint_path=self.cp, resume=True)
            call.assert_not_called()
            self.assertEqual(final, expected)

    def test_interrupted_guidance_consumes_slot_without_claiming_call_success(self):
        options = dict(strategy="llm_guided", llm_client=Client(),
                       provider_identity={"provider": "fake", "model": "test"})
        with patch("backend.evolution.regression_search._evaluate", return_value=GOOD), patch(
                "backend.ai.regression_guidance.select_candidate", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.search(**options, checkpoint_path=self.cp)
        with patch("backend.evolution.regression_search._evaluate", return_value=GOOD), patch(
                "backend.ai.regression_guidance.select_candidate") as call:
            final = self.search(**options, checkpoint_path=self.cp, resume=True)
            call.assert_not_called()
            self.assertEqual(final["actual_model_calls"], 0)
            self.assertEqual(final["uncertain_model_call_attempts"], 1)
            self.assertEqual(final["llm_attempts"][0]["error_type"], "InterruptedGuidance")
            self.assertEqual(final["actual_fit_evaluations"], 15)

    def test_hard_process_exit_releases_lock_and_never_retries_inflight_fit(self):
        proc = mp.get_context("spawn").Process(target=hard_exit, args=(self.csv, self.cp))
        proc.start()
        proc.join(20)
        if proc.is_alive():
            proc.terminate()
            proc.join()
            self.fail("Crash fixture did not exit.")
        self.assertEqual(proc.exitcode, 23)
        proc.close()
        self.assertEqual(self.state()["inflight"]["kind"], "fit")
        with patch("backend.evolution.regression_search._evaluate", return_value=GOOD) as fit:
            final = self.search(checkpoint_path=self.cp, resume=True, max_evaluations=3,
                                timeout_seconds=2, search_timeout_seconds=30)
            self.assertEqual(fit.call_count, 2)
            self.assertEqual(final["result"]["attempts"][0]["error_type"], "InterruptedFit")
            first = candidates()[0]
            self.assertTrue(all(call.args[0] != first for call in fit.call_args_list))
            self.assertGreaterEqual(self.state()["elapsed_seconds"], 2)

    def test_checkpoint_mismatch_starts_no_fit_and_preserves_bytes(self):
        with patch("backend.evolution.regression_search._evaluate", return_value=GOOD):
            self.search(checkpoint_path=self.cp, pause_after_evaluations=2)
        original = self.cp.read_bytes()
        with patch("backend.evolution.regression_search._evaluate") as fit:
            for change in ({"max_evaluations": 16}, {"sampling_seed": 18},
                           {"numeric_columns": []}, {"strategy": "random"}):
                with self.assertRaises(ValueError):
                    self.search(checkpoint_path=self.cp, resume=True, **change)
            self.csv.write_text(self.csv.read_text().replace("0,g0,0.0", "0,g0,0.1"))
            with self.assertRaises(ValueError):
                self.search(checkpoint_path=self.cp, resume=True)
            fit.assert_not_called()
        self.assertEqual(self.cp.read_bytes(), original)

    def test_runtime_code_and_provider_mismatch_rejected(self):
        with patch("backend.evolution.regression_search._evaluate", return_value=GOOD):
            self.search(checkpoint_path=self.cp, pause_after_evaluations=2)
        with patch("backend.evolution.regression_search._evaluate") as fit:
            with patch("backend.evolution.regression_checkpoint.implementation", return_value={}):
                with self.assertRaises(ValueError):
                    self.search(checkpoint_path=self.cp, resume=True)
            with patch("backend.evolution.regression_checkpoint.current_search_environment", return_value={}):
                with self.assertRaises(ValueError):
                    self.search(checkpoint_path=self.cp, resume=True)
            with self.assertRaises(ValueError):
                self.search(checkpoint_path=self.cp, resume=True, provider_identity={"changed": True})
            fit.assert_not_called()

    def test_corruption_and_inconsistent_state_rejected(self):
        with patch("backend.evolution.regression_search._evaluate", return_value=GOOD):
            self.search(checkpoint_path=self.cp, pause_after_evaluations=2)
        original = self.cp.read_bytes()
        mutations = [
            lambda p: p["state"].update(model_calls=9),
            lambda p: p["state"].update(elapsed_seconds=-1),
            lambda p: p["state"]["attempts"].append(p["state"]["attempts"][0]),
            lambda p: p["state"].update(rng_state=[1, 2, 3]),
            lambda p: p["state"]["attempts"][0]["metrics"].update(rmse=-1),
        ]
        with patch("backend.evolution.regression_search._evaluate") as fit:
            for mutation in mutations:
                self.cp.write_bytes(original)
                self.change(mutation)
                with self.assertRaises(ValueError):
                    self.search(checkpoint_path=self.cp, resume=True)
            self.cp.write_bytes(original.replace(b'"version":1', b'"version":2'))
            with self.assertRaises(ValueError):
                self.search(checkpoint_path=self.cp, resume=True)
            self.cp.write_text("{")
            with self.assertRaises(ValueError):
                self.search(checkpoint_path=self.cp, resume=True)
            fit.assert_not_called()

    def test_lifetime_time_budget_cannot_be_reset(self):
        with patch("backend.evolution.regression_search._evaluate", return_value=GOOD):
            self.search(checkpoint_path=self.cp, pause_after_evaluations=2)
        self.change(lambda p: p["state"].update(elapsed_seconds=180))
        with patch("backend.evolution.regression_search._evaluate") as fit:
            r = self.search(checkpoint_path=self.cp, resume=True)
            self.assertEqual(r["actual_fit_evaluations"], 2)
            self.assertEqual(r["result"]["stop_reason"], "search_timeout")
            fit.assert_not_called()

    def test_concurrent_writer_existing_and_missing_paths_rejected(self):
        with patch("backend.evolution.regression_search._evaluate") as fit:
            with self.assertRaises(ValueError):
                self.search(checkpoint_path=self.cp, resume=True)
            with checkpoint_session(self.cp, False):
                with self.assertRaises(ValueError):
                    self.search(checkpoint_path=self.cp)
            fit.assert_not_called()
        with patch("backend.evolution.regression_search._evaluate", return_value=GOOD):
            self.search(checkpoint_path=self.cp, pause_after_evaluations=2)
        with patch("backend.evolution.regression_search._evaluate") as fit:
            with self.assertRaises(ValueError):
                self.search(checkpoint_path=self.cp)
            fit.assert_not_called()

    def test_atomic_save_failure_retains_prior_checkpoint_and_starts_no_fit(self):
        with patch("backend.evolution.regression_search._evaluate", return_value=GOOD):
            self.search(checkpoint_path=self.cp, pause_after_evaluations=2)
        old = self.cp.read_bytes()
        with patch("backend.evolution.regression_checkpoint.os.replace", side_effect=OSError("disk")), patch(
                "backend.evolution.regression_search._evaluate") as fit:
            with self.assertRaises(OSError):
                self.search(checkpoint_path=self.cp, resume=True)
            fit.assert_not_called()
        self.assertEqual(self.cp.read_bytes(), old)
        self.assertEqual(list(self.cp.parent.glob(".search.json-*")), [])

    def test_real_workers_resume_and_final_validation(self):
        expected = self.search(max_evaluations=3)
        self.search(max_evaluations=3, checkpoint_path=self.cp, pause_after_evaluations=1)
        final = self.search(max_evaluations=3, checkpoint_path=self.cp, resume=True)
        self.assertEqual(final, expected)
        self.assertEqual(_validate(final), final)

    def test_failed_fits_are_preserved_without_retry(self):
        failure = {"status": "failed", "error_type": "TimeoutError"}
        with patch("backend.evolution.regression_search._evaluate", return_value=failure):
            self.search(checkpoint_path=self.cp, pause_after_evaluations=2)
        with patch("backend.evolution.regression_search._evaluate", return_value=GOOD) as fit:
            result = self.search(checkpoint_path=self.cp, resume=True)
            self.assertEqual(fit.call_count, 13)
            self.assertEqual([a["status"] for a in result["result"]["attempts"][:2]],
                             ["failed", "failed"])
            failed = [a["pipeline"] for a in result["result"]["attempts"][:2]]
            self.assertTrue(all(call.args[0] not in failed for call in fit.call_args_list))

    def test_interactive_cli_forwards_regression_checkpoint_options(self):
        from scripts.choose_csv_task import main
        with patch("builtins.input", side_effect=["y", ""]), patch(
                "scripts.demo_csv_search.main", return_value={}) as run:
            main(["--csv", str(self.csv), "--task", "regression",
                  "--checkpoint", str(self.cp), "--resume", "--pause-after", "2"])
            options = run.call_args.args[0]
            self.assertIn("--resume", options)
            self.assertEqual(options[options.index("--checkpoint") + 1], str(self.cp))
            self.assertEqual(options[options.index("--pause-after") + 1], "2")

    def test_invalid_pause_resume_controls(self):
        with patch("backend.evolution.regression_search._evaluate") as fit:
            for options in ({"resume": True}, {"pause_after_evaluations": 1},
                            {"checkpoint_path": self.cp, "pause_after_evaluations": 0},
                            {"checkpoint_path": self.cp, "pause_after_evaluations": True},
                            {"checkpoint_path": self.cp, "strategy": "llm_guided", "llm_client": Client()}):
                with self.assertRaises(ValueError):
                    self.search(**options)
            fit.assert_not_called()


if __name__ == "__main__":
    unittest.main()
