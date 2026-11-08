import json
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import StratifiedKFold
from jsonschema import validate

from backend.evolution import discovery_v2 as d


class DiscoveryV2Tests(unittest.TestCase):
    def setUp(self):
        data = load_iris(as_frame=True)
        self.X, self.y = data.data, data.target
        self.kwargs = dict(numeric_columns=list(self.X), categorical_columns=[],
                           seed=17, folds=3, max_fits=21, max_calls=1)

    def test_balanced_space_and_builders(self):
        grid = d.search_space()
        self.assertEqual(len(grid), 720)
        self.assertEqual(len({d.digest(s) for s in grid}), 720)
        for family in {s['model'] for s in grid}:
            specs = [s for s in grid if s['model'] == family]
            self.assertEqual(len(specs), 144)
            model = d.build(specs[0], list(self.X), [], 17)
            self.assertEqual(len(model.fit(self.X.iloc[:120], self.y.iloc[:120])
                                 .predict(self.X.iloc[120:])), 30)
            validate(specs[-1], d.proposal_schema(grid))

    def test_reproducibility_budget_and_unique_records(self):
        a = d.run(self.X, self.y, **self.kwargs)
        b = d.run(self.X, self.y, **self.kwargs)
        self.assertEqual(a, b)
        self.assertEqual(a['actual_fits'], 21)
        self.assertEqual(a['actual_calls'], 0)
        self.assertEqual(len({r['candidate_id'] for r in a['records']}), 7)
        self.assertTrue(all(len(r['fold_scores']) == 3 for r in a['records']))

    def test_preprocessing_and_selection_fit_on_training_folds(self):
        spec = next(s for s in d.search_space() if s['model'] == 'logistic_regression'
                    and s['features'] == 'top50' and s['scaler'] == 'standard')
        for train, valid in StratifiedKFold(3, shuffle=True, random_state=17).split(self.X, self.y):
            changed = self.X.copy()
            changed.iloc[valid] += 100000
            fitted = d.build(spec, list(self.X), [], 17).fit(changed.iloc[train], self.y.iloc[train])
            numeric = fitted.named_steps['preprocessing'].named_transformers_['numeric']
            np.testing.assert_allclose(numeric.named_steps['scaler'].mean_, self.X.iloc[train].mean())

    def test_shared_folds_and_warm_starts(self):
        a = d.run(self.X, self.y, mode='evolution', **self.kwargs)
        b = d.run(self.X, self.y, mode='random', **self.kwargs)
        self.assertEqual(a['fold_sha256'], b['fold_sha256'])
        self.assertEqual(a['records'][:5], b['records'][:5])

    def test_random_selection_uses_same_decision_cap(self):
        result = d.run(self.X, self.y, mode='random',
                       **(self.kwargs | {'max_fits': 27}))
        self.assertEqual(sum(r['origin'] == 'random_selection' for r in result['records']), 1)
        self.assertEqual(result['actual_calls'], 0)

    def test_pool_and_proposal_are_evaluated(self):
        for mode in ('pool', 'proposal'):
            class Client:
                def generate(self, prompt, **kwargs):
                    payload = json.loads(prompt)
                    if mode == 'pool':
                        return json.dumps({'candidate_id': next(iter(payload['candidates']))})
                    known = set(payload['excluded_ids'])
                    return json.dumps(next(s for s in d.search_space() if d.digest(s) not in known))
            result = d.run(self.X, self.y, mode=mode, client=Client(), **self.kwargs)
            self.assertEqual(result['actual_calls'], 1)
            self.assertEqual(result['decisions'][0]['status'], 'accepted')
            self.assertEqual(result['records'][5]['origin'], 'llm_' + mode)

    def test_invalid_proposal_consumes_call_without_retry(self):
        class Client:
            def generate(self, *args, **kwargs):
                return '{"model":"svm","model":"knn"}'
        result = d.run(self.X, self.y, mode='proposal', client=Client(), **self.kwargs)
        self.assertEqual(result['actual_calls'], 1)
        self.assertEqual(result['decisions'][0]['status'], 'rejected')
        self.assertEqual(result['actual_fits'], 21)

    def test_failed_fits_are_counted_and_not_repeated(self):
        with patch.object(d.Pipeline, 'fit', side_effect=RuntimeError('fixture')):
            result = d.run(self.X, self.y, **self.kwargs)
        self.assertEqual(result['actual_fits'], 21)
        self.assertIsNone(result['best'])
        self.assertTrue(all(len(r['errors']) == 3 for r in result['records']))

    def test_controls_rejected_before_fits(self):
        with patch.object(d.Pipeline, 'fit', side_effect=AssertionError('must not fit')):
            for changes in ({'folds': True}, {'max_fits': 14}, {'mode': 'bad'}, {'seed': -1}):
                with self.assertRaises(ValueError):
                    d.run(self.X, self.y, **(self.kwargs | changes))


if __name__ == '__main__':
    unittest.main()
