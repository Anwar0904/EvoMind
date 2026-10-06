from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from backend.evaluation.study_ledger import StudyLedger


class StudyLedgerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / "ledger"
        self.plan = {
            "schema_version": "1.0",
            "study_id": "fixture",
            "configuration": {"implementation": "frozen", "seed": 17},
            "batches": [
                {"key": "iris", "fits": 12, "calls": 2},
                {"key": "wine", "fits": 12, "calls": 2},
            ],
            "total_fit_cap": 24,
            "total_call_cap": 4,
        }

    def path_for(self, key, kind):
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
        return self.root / f"{digest}.{kind}.json"

    def test_duplicate_claim_remains_blocked_after_reopening(self):
        ledger = StudyLedger.create(self.root, self.plan)
        ledger.reserve("iris")
        with self.assertRaises(FileExistsError):
            StudyLedger(self.root).reserve("iris")
        self.assertEqual(ledger.reserve("wine")["batch"]["fits"], 12)

    def test_concurrent_claims_have_only_one_winner(self):
        StudyLedger.create(self.root, self.plan)

        def claim(_):
            try:
                StudyLedger(self.root).reserve("iris")
                return True
            except FileExistsError:
                return False

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(claim, range(8)))
        self.assertEqual(sum(results), 1)

    def test_failed_batch_keeps_full_reservation_and_unknown_counts(self):
        ledger = StudyLedger.create(self.root, self.plan)
        reservation = ledger.reserve("iris")
        outcome = ledger.record_outcome(
            reservation, status="failed",
            evidence={"error_type": "TimeoutError"},
        )
        self.assertEqual(outcome["reserved_fits"], 12)
        self.assertEqual(outcome["reserved_calls"], 2)
        self.assertIsNone(outcome["actual_fits"])
        self.assertIsNone(outcome["actual_calls"])
        with self.assertRaisesRegex(ValueError, "outcome already exists"):
            ledger.reserve("iris")
        with self.assertRaises(FileExistsError):
            ledger.record_outcome(reservation, status="failed")

    def test_completed_outcome_requires_bounded_actual_counts(self):
        ledger = StudyLedger.create(self.root, self.plan)
        reservation = ledger.reserve("iris")
        for fits, calls in ((None, 1), (1, None), (13, 1), (1, 3),
                            (True, 1), (1, -1), (1.0, 1)):
            with self.subTest(fits=fits, calls=calls):
                with self.assertRaises(ValueError):
                    ledger.record_outcome(
                        reservation, status="completed",
                        actual_fits=fits, actual_calls=calls,
                    )
        outcome = ledger.record_outcome(
            reservation, status="completed",
            actual_fits=9, actual_calls=1,
            evidence={"summary_path": "fixture/summary.json"},
        )
        saved = json.loads(
            self.path_for("iris", "outcome").read_text(encoding="utf-8")
        )
        self.assertEqual(saved, outcome)
        self.assertEqual(outcome["reserved_fits"], 12)

    def test_changed_manifest_and_changed_claim_are_rejected(self):
        ledger = StudyLedger.create(self.root, self.plan)
        reservation = ledger.reserve("iris")
        changed = deepcopy(reservation)
        changed["reservation_id"] = "different"
        with self.assertRaisesRegex(ValueError, "Reservation differs"):
            ledger.record_outcome(changed, status="failed")

        altered = deepcopy(self.plan)
        altered["configuration"]["seed"] = 23
        (self.root / "manifest.json").write_text(
            json.dumps(altered), encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "manifest changed"):
            ledger.reserve("wine")
        with self.assertRaisesRegex(ValueError, "manifest changed"):
            ledger.record_outcome(reservation, status="failed")

    def test_invalid_plans_create_no_manifest(self):
        bad_plans = []
        for key, value in (
            ("total_fit_cap", 23), ("total_call_cap", 3),
            ("total_fit_cap", True), ("total_call_cap", -1),
            ("configuration", {}), ("batches", []),
        ):
            plan = deepcopy(self.plan)
            plan[key] = value
            bad_plans.append(plan)
        duplicate = deepcopy(self.plan)
        duplicate["batches"][1]["key"] = "iris"
        bad_plans.append(duplicate)
        nonfinite = deepcopy(self.plan)
        nonfinite["configuration"]["value"] = float("nan")
        bad_plans.append(nonfinite)

        for plan in bad_plans:
            with self.subTest(plan=plan):
                with self.assertRaises(ValueError):
                    StudyLedger.create(self.root, plan)
                self.assertFalse((self.root / "manifest.json").exists())

    def test_unknown_batch_creates_no_claim(self):
        ledger = StudyLedger.create(self.root, self.plan)
        for key in ("unknown", "../escape", None):
            with self.subTest(key=key):
                with self.assertRaises(ValueError):
                    ledger.reserve(key)
        self.assertEqual(
            [path.name for path in self.root.iterdir()], ["manifest.json"],
        )

    def test_corrupt_existing_claim_blocks_repeat(self):
        ledger = StudyLedger.create(self.root, self.plan)
        self.path_for("iris", "reservation").write_text(
            '{"partial":', encoding="utf-8",
        )
        with self.assertRaises(FileExistsError):
            ledger.reserve("iris")

    def test_manifest_creation_cannot_overwrite_existing_study(self):
        StudyLedger.create(self.root, self.plan)
        original = (self.root / "manifest.json").read_bytes()
        with self.assertRaises(FileExistsError):
            StudyLedger.create(self.root, self.plan)
        self.assertEqual((self.root / "manifest.json").read_bytes(), original)

    def test_snapshots_are_independent(self):
        ledger = StudyLedger.create(self.root, self.plan)
        self.plan["configuration"]["seed"] = 99
        snapshot = ledger.manifest
        snapshot["configuration"]["seed"] = 100
        self.assertEqual(ledger.manifest["configuration"]["seed"], 17)
        reservation = ledger.reserve("iris")
        reservation["batch"]["fits"] = 0
        saved = json.loads(
            self.path_for("iris", "reservation").read_text(encoding="utf-8")
        )
        self.assertEqual(saved["batch"]["fits"], 12)


if __name__ == "__main__":
    unittest.main()
