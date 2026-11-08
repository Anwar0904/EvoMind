import copy
import json
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris

from backend.evolution import discovery_v2 as d
from backend.evolution.context_v2 import development_profile, measured_memory
from backend.evaluation.research_variants_v2 import run_variant


def record(spec, score=.5):
    return dict(candidate_id=d.digest(spec), pipeline=copy.deepcopy(spec),
                mean_f1=score, fold_scores=[score]*3 if score is not None else [],
                errors=[], converged=True)


class ContextTests(unittest.TestCase):
    def setUp(self):
        self.grid = d.search_space()

    def test_mixed_profile_contains_aggregates_without_raw_names_or_values(self):
        X = pd.DataFrame({'private_age': [1., np.nan, 3., 4.],
                          'private_city': ['SECRET_A', 'SECRET_B', None, 'SECRET_A']})
        y = pd.Series(['LABEL_A', 'LABEL_A', 'LABEL_A', 'LABEL_B'])
        before = X.copy(deep=True)
        result = development_profile(X, y, numeric_columns=['private_age'],
                                     categorical_columns=['private_city'])
        encoded = json.dumps(result, allow_nan=False)
        for private in ('private_age', 'private_city', 'SECRET_A', 'SECRET_B', 'LABEL_A'):
            self.assertNotIn(private, encoded)
        self.assertEqual(result['minority_fraction'], .25)
        self.assertEqual(result['feature_details'][0]['sample_missing_fraction'], .25)
        self.assertEqual(result['feature_details'][1]['sample_unique_count'], 2)
        pd.testing.assert_frame_equal(X, before)

    def test_profile_limits_and_extreme_numbers_stay_finite(self):
        X = pd.DataFrame({f'x{i}': [-1e308, 1e308, 0., np.nan]*600 for i in range(12)})
        y = pd.Series([0, 1, 0, 1]*600)
        result = development_profile(X, y, numeric_columns=list(X), categorical_columns=[])
        self.assertEqual(result['sample_rows'], 2000)
        self.assertEqual(len(result['feature_details']), 8)
        self.assertEqual(result['feature_details_omitted'], 4)
        json.dumps(result, allow_nan=False)

    def test_invalid_development_inputs_are_rejected(self):
        X = pd.DataFrame({'x': [1., float('inf'), 3., 4.]})
        with self.assertRaises(ValueError):
            development_profile(X, pd.Series([0, 1, 0, 1]), numeric_columns=['x'], categorical_columns=[])

    def test_old_winners_survive_recent_window_and_memory_is_bounded(self):
        records = [record(spec, .95 if i == 0 else .2) for i, spec in enumerate(self.grid[:40])]
        for family in ('random_forest', 'gradient_boosting', 'svm', 'knn'):
            records.append(record(next(s for s in self.grid if s['model'] == family), .5))
        feedback = measured_memory(records, self.grid)
        self.assertIn(records[0]['candidate_id'], {r['candidate_id'] for r in feedback})
        self.assertLessEqual(len(feedback), 12)
        self.assertEqual(len({r['candidate_id'] for r in feedback}), len(feedback))

    def test_failures_and_nonconvergence_are_retained_without_messages(self):
        failed = record(self.grid[0], None)
        failed['errors'] = ['RuntimeError: SECRET_MESSAGE']
        warning = record(self.grid[1], None)
        warning.update(fold_scores=[.4, .5, .6], converged=False)
        records = [failed, warning] + [record(s) for s in self.grid[2:30]]
        feedback = measured_memory(records, self.grid)
        by_id = {r['candidate_id']: r for r in feedback}
        self.assertEqual(by_id[failed['candidate_id']]['state'], 'failed')
        self.assertEqual(by_id[failed['candidate_id']]['errors'], ['OtherFailure'])
        self.assertEqual(by_id[warning['candidate_id']]['state'], 'nonconverged')
        self.assertNotIn('SECRET_MESSAGE', json.dumps(feedback))

    def test_feedback_snapshot_is_independent_and_deterministic(self):
        records = [record(self.grid[0])]
        before = copy.deepcopy(records)
        a, b = measured_memory(records, self.grid), measured_memory(records, self.grid)
        self.assertEqual(a, b)
        a[0]['pipeline']['scaler'] = 'changed'
        a[0]['fold_scores'].append(.9)
        self.assertEqual(records, before)

    def test_bad_fold_scores_or_forged_records_are_rejected(self):
        for update in ({'fold_scores': [float('nan')]}, {'fold_scores': [2.]},
                       {'candidate_id': 'fake'}, {'converged': 'yes'}):
            with self.assertRaises(ValueError):
                measured_memory([record(self.grid[0]) | update], self.grid)

    def test_fold_feedback_is_bounded_with_omission_count(self):
        item = record(self.grid[0])
        item['fold_scores'] = [.5]*20
        result = measured_memory([item], self.grid)[0]
        self.assertEqual(len(result['fold_scores']), 8)
        self.assertEqual(result['fold_scores_omitted'], 12)

    def test_actual_provider_payload_withholds_feedback_and_preserves_context(self):
        data = load_iris(as_frame=True)
        controls = dict(numeric_columns=list(data.data), categorical_columns=[],
                        seed=17, folds=3, max_fits=18, max_calls=1, fit_timeout_seconds=1)
        for mode in ('pool', 'proposal'):
            prompts = []
            class Client:
                def generate(self, prompt, **kwargs):
                    prompts.append(json.loads(prompt))
                    return '{}'
            with patch('backend.evaluation.fold_worker_v2.evaluate_fold', return_value={
                    'status': 'completed', 'score': .5, 'converged': True}):
                for suffix in ('without_feedback', 'with_feedback'):
                    result = run_variant(data.data, data.target, client=Client(),
                                         variant=mode+'_'+suffix, **controls)
                    self.assertEqual(result['actual_calls'], 1)
            self.assertEqual(prompts[0]['feedback'], [])
            self.assertEqual(len(prompts[1]['feedback']), 5)
            self.assertEqual(prompts[1]['dataset_summary']['scope'], 'development')
            prompts[0].pop('feedback')
            prompts[1].pop('feedback')
            self.assertEqual(prompts[0], prompts[1])


if __name__ == '__main__':
    unittest.main()
