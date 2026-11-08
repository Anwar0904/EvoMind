import random
import unittest
from unittest.mock import patch

from sklearn.datasets import load_iris
from backend.evolution import discovery_v2_1 as engine
from backend.evaluation.research_variants_v2_1 import run_variant


class SelectionDeadlineTests(unittest.TestCase):
    def test_expired_random_selection_keeps_zero_fit_evidence(self):
        X, y = load_iris(as_frame=True, return_X_y=True)
        clock = [0]
        original = random.Random
        selection_seed = int(engine.digest({'seed': 17, 'stream': 'selection'}), 16)

        class DeadlineRandom(original):
            def __init__(self, seed=None):
                super().__init__(seed)
                self.selection_stream = seed == selection_seed

            def choice(self, values):
                value = super().choice(values)
                if self.selection_stream:
                    clock[0] = 100
                return value

        with patch.object(engine.random, 'Random', DeadlineRandom), \
             patch.object(engine.time, 'monotonic', side_effect=lambda: clock[0]), \
             patch.object(engine, 'build', wraps=engine.build) as build, \
             patch('backend.evaluation.fold_worker_v2.evaluate_fold', return_value={
                 'status': 'completed', 'score': .5, 'converged': True,
             }) as fold:
            result = run_variant(
                X, y, variant='random_selection', numeric_columns=list(X.columns),
                categorical_columns=[], seed=17, folds=3, max_fits=21,
                max_calls=1, fit_timeout_seconds=1, deadline_at=50,
            )

        self.assertEqual(fold.call_count, 15)
        self.assertEqual(build.call_count, 5)
        self.assertEqual(result['actual_fits'], 15)
        self.assertEqual(result['actual_calls'], 0)
        self.assertEqual(result['selection_opportunities'], 1)
        self.assertEqual(len(result['records']), 6)
        record = result['records'][-1]
        self.assertEqual(record['origin'], 'random_selection')
        self.assertEqual(record['fold_attempts'], 0)
        self.assertEqual(record['fold_scores'], [])
        self.assertEqual(record['errors'], ['SearchDeadline'])
        self.assertIsNone(record['mean_f1'])


if __name__ == '__main__':
    unittest.main()
