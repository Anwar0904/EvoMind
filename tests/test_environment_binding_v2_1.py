import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from sklearn.datasets import load_iris
from backend.evaluation import bounded_research_v2_1 as b
from backend.evaluation.study_ledger import StudyLedger


class EnvironmentBindingTests(unittest.TestCase):
    def setUp(self):
        data = load_iris(as_frame=True)
        self.X, self.y = data.data, data.target
        self.environment = {"python": "test-version", "packages": {"numpy": "test-version"}}
        mock = patch.object(b, "current_search_environment", return_value=self.environment)
        mock.start()
        self.addCleanup(mock.stop)
        self.plan = b.build_plan(
            self.X, self.y, variant="evolution", numeric_columns=list(self.X),
            categorical_columns=[], folds=3, max_fits=15,
        )
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "ledger"

    def test_plan_copies_environment_and_hash_covers_it(self):
        self.environment["packages"]["numpy"] = "changed"
        self.assertNotEqual(self.environment, self.plan["environment"])
        changed = copy.deepcopy(self.plan)
        changed["environment"] = self.environment
        self.assertNotEqual(b.digest({k: v for k, v in changed.items() if k != "plan_sha256"}),
                            self.plan["plan_sha256"])

    def test_changed_environment_blocks_ledger_and_reservation(self):
        b.create_ledger(self.root, [self.plan])
        self.environment["python"] = "changed"
        with self.assertRaises(ValueError):
            b.create_ledger(self.root.parent / "other", [self.plan])
        self.assertFalse((self.root.parent / "other").exists())
        with patch.object(b, "_execute") as execute:
            with self.assertRaises(ValueError):
                b.execute_reserved(self.root, self.plan, self.X, self.y)
            execute.assert_not_called()
        StudyLedger(self.root).check_available(self.plan["plan_sha256"])

    def test_worker_rejects_change_before_search(self):
        self.environment["python"] = "changed"
        path = self.root.parent / "worker.json"
        with patch.object(b, "run_variant") as run:
            b._child(path, self.plan, self.X, self.y, 0)
            run.assert_not_called()
        self.assertEqual(json.loads(path.read_text())["status"], "worker_error")

    def test_worker_records_environment_and_rejects_midrun_change(self):
        for changed in (False, True):
            with self.subTest(changed=changed):
                path = self.root.parent / f"worker-{changed}.json"
                def search(*args, **kwargs):
                    if changed:
                        self.environment["python"] = "changed"
                    return {"stub": True}
                with patch.object(b, "run_variant", side_effect=search):
                    b._child(path, self.plan, self.X, self.y, 0)
                message = json.loads(path.read_text())
                self.assertEqual(message["status"], "worker_error" if changed else "completed")
                if not changed:
                    self.assertEqual(message["environment"], self.plan["environment"])

    def test_missing_worker_evidence_fails_without_refunding(self):
        b.create_ledger(self.root, [self.plan])
        with patch.object(b, "_execute", return_value={"status": "completed"}):
            outcome = b.execute_reserved(self.root, self.plan, self.X, self.y)
        self.assertEqual(outcome["status"], "failed")
        self.assertIsNone(outcome["actual_fits"])
        with self.assertRaises((ValueError, FileExistsError)):
            StudyLedger(self.root).reserve(self.plan["plan_sha256"])


if __name__ == "__main__":
    unittest.main()
