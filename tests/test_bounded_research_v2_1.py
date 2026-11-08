import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from sklearn.datasets import load_iris
from backend.evaluation import bounded_research_v2_1 as b
from backend.evaluation.study_ledger import StudyLedger


class BoundedResearchV21Tests(unittest.TestCase):
    def setUp(self):
        data = load_iris(as_frame=True)
        self.X, self.y = data.data, data.target
        self.options = dict(variant='evolution', numeric_columns=list(self.X),
                            categorical_columns=[], folds=3, max_fits=15, seed=17)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / 'ledger'

    def test_preparation_has_no_execution_and_refuses_overwrite(self):
        with patch.object(b, '_execute', side_effect=AssertionError('must not run')):
            plan = b.build_plan(self.X, self.y, **self.options)
            ledger = b.create_ledger(self.root, [plan])
            self.assertEqual(ledger.manifest['total_fit_cap'], 15)
            self.assertEqual(ledger.manifest['total_call_cap'], 0)
            with self.assertRaises(FileExistsError):
                b.create_ledger(self.root, [plan])

    def test_spawned_search_finishes_and_cannot_repeat(self):
        plan = b.build_plan(self.X, self.y, timeout_seconds=60, **self.options)
        b.create_ledger(self.root, [plan])
        result = b.execute_reserved(self.root, plan, self.X, self.y)
        self.assertEqual(result['status'], 'completed')
        self.assertEqual(result['actual_fits'], 15)
        self.assertEqual(result['actual_calls'], 0)
        with self.assertRaises((ValueError, FileExistsError)):
            b.execute_reserved(self.root, plan, self.X, self.y)

    def test_process_timeout_keeps_full_reservation_and_unknown_counts(self):
        plan = b.build_plan(self.X, self.y, timeout_seconds=.001, **self.options)
        b.create_ledger(self.root, [plan])
        result = b.execute_reserved(self.root, plan, self.X, self.y)
        self.assertEqual(result['status'], 'inconclusive')
        self.assertEqual(result['evidence']['status'], 'timed_out')
        self.assertEqual(result['reserved_fits'], 15)
        self.assertIsNone(result['actual_fits'])
        with self.assertRaises((ValueError, FileExistsError)):
            StudyLedger(self.root).reserve(plan['plan_sha256'])

    def test_changed_data_is_rejected_before_reservation(self):
        plan = b.build_plan(self.X, self.y, **self.options)
        b.create_ledger(self.root, [plan])
        changed = self.X.copy()
        changed.iloc[0, 0] += 1
        with self.assertRaises(ValueError):
            b.execute_reserved(self.root, plan, changed, self.y)
        StudyLedger(self.root).check_available(plan['plan_sha256'])

    def test_crash_claim_is_not_reused(self):
        plan = b.build_plan(self.X, self.y, **self.options)
        ledger = b.create_ledger(self.root, [plan])
        ledger.reserve(plan['plan_sha256'])
        with patch.object(b, '_execute', side_effect=AssertionError('must not run')):
            with self.assertRaises((ValueError, FileExistsError)):
                b.execute_reserved(self.root, plan, self.X, self.y)

    def test_worker_failure_has_unknown_counts_and_no_refund(self):
        plan = b.build_plan(self.X, self.y, **self.options)
        b.create_ledger(self.root, [plan])
        with patch.object(b, '_execute', return_value={'status': 'worker_error'}):
            result = b.execute_reserved(self.root, plan, self.X, self.y)
        self.assertEqual(result['status'], 'inconclusive')
        self.assertIsNone(result['actual_calls'])
        self.assertEqual(result['reserved_fits'], 15)

    def test_changed_implementation_is_rejected_before_reservation(self):
        plan = b.build_plan(self.X, self.y, **self.options)
        b.create_ledger(self.root, [plan])
        with patch.object(b, 'implementation_hash', return_value='changed'):
            with self.assertRaises(ValueError):
                b.execute_reserved(self.root, plan, self.X, self.y)
        StudyLedger(self.root).check_available(plan['plan_sha256'])

    def test_invalid_controls_do_not_create_a_ledger(self):
        with self.assertRaises(ValueError):
            b.build_plan(self.X, self.y, **(self.options | {'max_fits': 14}))
        self.assertFalse(self.root.exists())


    def test_random_selection_opportunity_budget(self):
        options = self.options | {
            "variant": "random_selection",
            "max_calls": 2,
        }

        plan = b.build_plan(self.X, self.y, **options)

        self.assertEqual(
            plan["protocol"], "bounded-research-v2.1/1.0"
        )
        self.assertEqual(
            plan["maximum_selection_opportunities"], 2
        )
        self.assertEqual(plan["maximum_calls"], 0)

        ledger = b.create_ledger(self.root, [plan])

        self.assertEqual(
            ledger.manifest["study_id"],
            "bounded-research-v2.1",
        )

    def test_rehashed_opportunity_budget_tampering_rejected(self):
        options = self.options | {
            "variant": "random_selection",
            "max_calls": 2,
        }

        plan = b.build_plan(self.X, self.y, **options)

        import copy

        changed = copy.deepcopy(plan)
        changed["maximum_selection_opportunities"] = 99

        changed["plan_sha256"] = b.digest({
            key: value
            for key, value in changed.items()
            if key != "plan_sha256"
        })

        with self.assertRaises(ValueError):
            b.create_ledger(self.root, [changed])

        self.assertFalse(self.root.exists())



if __name__ == '__main__':
    unittest.main()
