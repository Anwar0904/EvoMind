import copy
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from sklearn.datasets import load_iris
from backend.evaluation import pure_random_v2 as r
from backend.evaluation import bounded_research_v2 as b
from backend.evaluation.study_ledger import StudyLedger
from backend.evolution import discovery_v2 as d


def offline_worker(path, plan, X, y, deadline):
    b._write(path, {'status': 'offline_transport_fixture'})


class PureRandomTests(unittest.TestCase):
    def setUp(self):
        data = load_iris(as_frame=True)
        self.X, self.y = data.data, data.target
        self.controls = dict(numeric_columns=list(self.X), categorical_columns=[],
                             seed=17, folds=3, max_fits=30)
        self.code = {'git_metadata_status': 'available', 'working_tree_dirty': False, 'code_commit': 'fixture'}
        patcher = patch.object(r, '_clean_code', return_value=self.code)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)/'ledger'

    def plan(self, **changes):
        return r.build_plan(self.X, self.y, **(self.controls | changes))

    def run_fake(self, plan, *, score=.5, converged=True, failure=None):
        value = {'status': 'completed', 'score': score, 'converged': converged}
        if failure:
            value = {'status': 'failed', 'error_type': failure}
        with patch.object(r, 'evaluate_fold', return_value=value) as evaluate:
            result = r._run(plan, self.X, self.y, time.monotonic()+60)
        self.assertTrue(r.validate_result(result, plan, self.X, self.y))
        return result, evaluate.call_count

    def test_preparation_reproducible_unique_and_independent(self):
        with patch.object(r, 'evaluate_fold') as evaluate:
            a, b = self.plan(), self.plan()
        self.assertEqual(a, b)
        self.assertEqual(len(a['candidate_order']), 720)
        self.assertEqual(len(set(a['candidate_order'])), 720)
        a['controls']['numeric_columns'].clear()
        self.assertEqual(self.controls['numeric_columns'], list(self.X))
        evaluate.assert_not_called()

    def test_shared_warm_starts_and_fold_partitions(self):
        plan = self.plan()
        result, _ = self.run_fake(plan)
        with patch('backend.evaluation.fold_worker_v2.evaluate_fold', return_value={
                'status': 'completed', 'score': .5, 'converged': True}):
            guided_reference = d.run(self.X, self.y, mode='evolution',
                numeric_columns=list(self.X), categorical_columns=[], seed=17,
                folds=3, max_fits=15, fit_timeout_seconds=30)
        self.assertEqual(result['fold_sha256'], guided_reference['fold_sha256'])
        self.assertEqual([v['candidate_id'] for v in result['records'][:5]],
                         [v['candidate_id'] for v in guided_reference['records']])
        self.assertEqual(result['dataset'], guided_reference['dataset'])

    def test_pure_random_choices_do_not_depend_on_scores(self):
        plan = self.plan()
        low, _ = self.run_fake(plan, score=.1)
        high, _ = self.run_fake(plan, score=.9)
        self.assertEqual([v['candidate_id'] for v in low['records']],
                         [v['candidate_id'] for v in high['records']])
        for record in low['records'][5:]:
            self.assertEqual(record['origin'], 'pure_random')
            self.assertEqual(record['parent_ids'], [])
            self.assertEqual(record['generation'], 0)

    def test_budget_and_zero_provider_calls(self):
        result, count = self.run_fake(self.plan(max_fits=31))
        self.assertEqual((result['actual_fits'], count, result['actual_calls']), (30, 30, 0))
        self.assertEqual(result['stop_reason'], 'fit_budget_exhausted')
        self.assertEqual(len(result['records']), 10)

    def test_failed_and_nonconverged_fits_count_without_winners_or_repeats(self):
        for changes in ({'failure': 'FoldTimeout'}, {'converged': False}):
            result, count = self.run_fake(self.plan(), **changes)
            self.assertEqual(count, 30)
            self.assertIsNone(result['best'])
            self.assertEqual(len({v['candidate_id'] for v in result['records']}), 10)

    def test_rehashed_false_order_fit_count_score_and_lineage_rejected(self):
        plan = self.plan()
        result, _ = self.run_fake(plan)
        for kind in ('order', 'fits', 'mean', 'lineage', 'calls'):
            changed = copy.deepcopy(result)
            if kind == 'order':
                changed['records'][0], changed['records'][1] = changed['records'][1], changed['records'][0]
            elif kind == 'fits':
                changed['actual_fits'] = 1
            elif kind == 'mean':
                changed['records'][0]['mean_f1'] = .99
            elif kind == 'lineage':
                changed['records'][5]['parent_ids'] = [changed['records'][0]['candidate_id']]
            else:
                changed['actual_calls'] = 1
            changed['result_sha256'] = d.digest({k:v for k,v in changed.items() if k != 'result_sha256'})
            with self.assertRaises(ValueError):
                r.validate_result(changed, plan, self.X, self.y)

    def test_invalid_controls_rejected_before_fit(self):
        with patch.object(r, 'evaluate_fold') as evaluate:
            for changes in ({'seed': True}, {'folds': 1}, {'max_fits': 14},
                            {'fit_timeout_seconds': 0}, {'timeout_seconds': float('nan')}):
                with self.assertRaises(ValueError):
                    self.plan(**changes)
            evaluate.assert_not_called()

    def test_expired_deadline_starts_no_fit(self):
        plan = self.plan()
        with patch.object(r, 'evaluate_fold') as evaluate:
            result = r._run(plan, self.X, self.y, time.monotonic()-1)
        evaluate.assert_not_called()
        self.assertEqual(result['actual_fits'], 0)
        self.assertEqual(result['stop_reason'], 'deadline_exhausted')
        self.assertTrue(r.validate_result(result, plan, self.X, self.y))

    def test_partial_deadline_counts_only_dispatched_fold(self):
        plan = self.plan()
        clock = [0]
        def fold(*args, **kwargs):
            clock[0] = 100
            return {'status': 'completed', 'score': .5, 'converged': True}
        with patch.object(r.time, 'monotonic', side_effect=lambda: clock[0]), patch.object(r, 'evaluate_fold', side_effect=fold):
            result = r._run(plan, self.X, self.y, 50)
        self.assertEqual(result['actual_fits'], 1)
        self.assertIsNone(result['best'])
        self.assertTrue(r.validate_result(result, plan, self.X, self.y))

    def test_ledger_is_exclusive_and_zero_call_cap(self):
        plan = self.plan()
        ledger = r.create_ledger(self.root, [plan])
        self.assertEqual(ledger.manifest['total_call_cap'], 0)
        with self.assertRaises(FileExistsError):
            r.create_ledger(self.root, [plan])

    def test_changed_data_is_rejected_before_reservation(self):
        plan = self.plan()
        r.create_ledger(self.root, [plan])
        changed = self.X.copy()
        changed.iloc[0, 0] += 1
        with self.assertRaises(ValueError):
            r.execute_reserved(self.root, plan, changed, self.y)
        StudyLedger(self.root).check_available(plan['plan_sha256'])

    def test_timeout_retains_full_claim_and_refuses_repeat(self):
        plan = self.plan()
        r.create_ledger(self.root, [plan])
        with patch.object(r, '_execute', return_value={'status': 'timed_out'}):
            outcome = r.execute_reserved(self.root, plan, self.X, self.y)
        self.assertEqual(outcome['status'], 'inconclusive')
        self.assertIsNone(outcome['actual_fits'])
        self.assertEqual(outcome['reserved_fits'], 30)
        with self.assertRaises((ValueError, FileExistsError)):
            r.execute_reserved(self.root, plan, self.X, self.y)

    def test_completed_result_roundtrip_and_no_repeat(self):
        plan = self.plan()
        r.create_ledger(self.root, [plan])
        result, _ = self.run_fake(plan)
        with patch.object(r, '_execute', return_value={'status': 'completed', 'result': result}):
            outcome = r.execute_reserved(self.root, plan, self.X, self.y)
        self.assertEqual(outcome['status'], 'completed')
        self.assertEqual(outcome['actual_fits'], 30)
        self.assertEqual(outcome['actual_calls'], 0)
        with self.assertRaises((ValueError, FileExistsError)):
            r.execute_reserved(self.root, plan, self.X, self.y)

    def test_spawned_transport_completes_without_training_or_network(self):
        plan = self.plan(timeout_seconds=20)
        message = r._execute(Path(self.temp.name)/'transport.json', plan, self.X, self.y, worker=offline_worker)
        self.assertEqual(message, {'status': 'offline_transport_fixture'})

    def test_rehashed_forged_plan_order_is_rejected(self):
        plan = self.plan()
        plan['candidate_order'][0], plan['candidate_order'][1] = plan['candidate_order'][1], plan['candidate_order'][0]
        plan['plan_sha256'] = d.digest({k:v for k,v in plan.items() if k != 'plan_sha256'})
        with patch.object(r, 'evaluate_fold') as evaluate:
            with self.assertRaises(ValueError):
                r._run(plan, self.X, self.y, time.monotonic()+60)
            evaluate.assert_not_called()


if __name__ == '__main__':
    unittest.main()
