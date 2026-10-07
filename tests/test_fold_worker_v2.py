import multiprocessing as mp
import time
import unittest
from unittest.mock import patch

from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.datasets import load_iris
from sklearn.dummy import DummyClassifier

from backend.evaluation import bounded_research_v2 as bounded
from backend.evaluation import fold_worker_v2 as worker
from backend.evolution.discovery_v2 import run


class SlowClassifier(ClassifierMixin, BaseEstimator):
    def fit(self, X, y):
        time.sleep(60)
        return self


class BrokenClassifier(ClassifierMixin, BaseEstimator):
    def fit(self, X, y):
        raise ValueError('fixture failure')


class FoldWorkerTests(unittest.TestCase):
    def setUp(self):
        data = load_iris(as_frame=True)
        self.X, self.y = data.data, data.target
        self.options = dict(numeric_columns=list(self.X), categorical_columns=[],
                            folds=3, max_fits=15, seed=17)

    def fold(self, estimator, timeout=15):
        return worker.evaluate_fold(estimator, self.X, self.y, self.X, self.y,
                                    timeout_seconds=timeout)

    def test_spawned_fit_and_score_complete(self):
        result = self.fold(DummyClassifier(strategy='most_frequent'))
        self.assertEqual(result['status'], 'completed')
        self.assertAlmostEqual(result['score'], 1/6)
        self.assertTrue(result['converged'])

    def test_slow_fit_times_out_and_is_reaped(self):
        before = {p.pid for p in mp.active_children()}
        started = time.monotonic()
        result = self.fold(SlowClassifier(), timeout=3)
        self.assertEqual(result['status'], 'timed_out')
        self.assertLess(time.monotonic() - started, 10)
        self.assertEqual({p.pid for p in mp.active_children()}, before)

    def test_failed_fit_returns_type_without_message(self):
        self.assertEqual(self.fold(BrokenClassifier()),
                         {'status': 'failed', 'error_type': 'ValueError'})

    def test_timeouts_are_charged_without_repeating_candidates(self):
        with patch.object(worker, 'evaluate_fold', return_value={
                'status': 'timed_out', 'error_type': 'FoldTimeout'}) as mocked:
            result = run(self.X, self.y, fit_timeout_seconds=1, **self.options)
        self.assertEqual(result['actual_fits'], 15)
        self.assertEqual(mocked.call_count, 15)
        self.assertIsNone(result['best'])
        self.assertEqual(len({r['candidate_id'] for r in result['records']}), 5)
        self.assertTrue(all(r['errors'] == ['FoldTimeout']*3 for r in result['records']))

    def test_expired_search_starts_no_fold_or_provider(self):
        client = unittest.mock.Mock()
        with patch.object(worker, 'evaluate_fold', side_effect=AssertionError):
            result = run(self.X, self.y, mode='pool', client=client,
                         fit_timeout_seconds=1, deadline_at=time.monotonic()-.1,
                         **self.options)
        self.assertEqual(result['actual_fits'], 0)
        self.assertEqual(result['actual_calls'], 0)
        self.assertEqual(result['stop_reason'], 'deadline_exhausted')
        client.generate.assert_not_called()

    def test_bounded_plan_requires_positive_fold_limit(self):
        plan = bounded.build_plan(self.X, self.y, variant='evolution', **self.options)
        self.assertEqual(plan['controls']['fit_timeout_seconds'], 30)
        for value in (None, 0, -1, True, float('inf')):
            with self.assertRaises(ValueError):
                bounded.build_plan(self.X, self.y, variant='evolution',
                                   fit_timeout_seconds=value, **self.options)
        with self.assertRaises(ValueError):
            bounded.build_plan(self.X, self.y, variant='evolution',
                               deadline_at=1, **self.options)

    def test_orphan_watchdog_exits(self):
        parent, done = unittest.mock.Mock(), unittest.mock.Mock()
        parent.is_alive.return_value = False
        done.wait.return_value = False
        with patch.object(worker.os, '_exit', side_effect=SystemExit) as stop:
            with self.assertRaises(SystemExit):
                worker._watchdog(time.monotonic()+60, done, parent)
        stop.assert_called_once_with(124)


if __name__ == '__main__':
    unittest.main()
