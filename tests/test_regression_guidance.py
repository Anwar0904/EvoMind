import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch
from backend.ai.regression_guidance import select_candidate
from backend.evolution.regression_search import run_csv_regression_search
from backend.ml.regression import candidates


class FakeClient:
    def __init__(self, mode='valid'):
        self.mode = mode

    def generate(self, prompt, *, schema=None, timeout_seconds=None):
        assert 'validation_metrics' in prompt and 'Minimize validation RMSE' in prompt
        assert 'reserved_test' not in prompt
        if self.mode == 'slow':
            time.sleep(10)
        if self.mode == 'error':
            raise RuntimeError('SECRET must not enter reports')
        return {'valid': '{"candidate_index": 0}', 'invalid': '{"candidate_index": true}',
                'outside': '{"candidate_index": 999}', 'extra': '{"candidate_index": 0, "extra": 1}',
                'json': 'not json'}.get(self.mode, '{}')


class RegressionGuidanceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / 'data.csv'
        self.path.write_text('x,y\n' + ''.join(f'{i},{i * 2 + (i % 3) * .1}\n' for i in range(80)))

    def tearDown(self):
        self.temp.cleanup()

    def run_search(self, **kwargs):
        with patch('backend.evolution.regression_search._evaluate', return_value={
                'status': 'completed', 'metrics': {'rmse': 1., 'mae': .8, 'r2': .9}}):
            return run_csv_regression_search(self.path, target_column='y', numeric_columns=['x'],
                                            strategy='llm_guided', **kwargs)

    def test_accepted_guidance_after_references_and_call_cap(self):
        r = self.run_search(llm_client=FakeClient(), max_evaluations=12)
        self.assertEqual(r['actual_model_calls'], 1)
        self.assertEqual(r['llm_attempts'][0]['after_evaluations'], 7)
        self.assertEqual(r['result']['history'][7]['operator'], 'llm_selection')
        self.assertEqual(len({json.dumps(a['pipeline'], sort_keys=True) for a in r['result']['attempts']}), 12)
        self.assertEqual(r['reserved_test_evaluation'], 'not_performed')

    def test_exhausted_fit_budget_or_no_feedback_makes_no_call(self):
        with patch('backend.ai.regression_guidance.select_candidate') as select:
            r = self.run_search(llm_client=FakeClient(), max_evaluations=7)
            select.assert_not_called()
            self.assertEqual(r['actual_model_calls'], 0)

    def test_bad_provider_falls_back_and_never_exposes_message(self):
        r = self.run_search(llm_client=FakeClient('error'), max_evaluations=9)
        self.assertEqual(r['llm_attempts'][0]['status'], 'failed')
        self.assertEqual(r['actual_fit_evaluations'], 9)
        self.assertNotIn('SECRET', json.dumps(r))
        self.assertNotEqual(r['result']['history'][7]['operator'], 'llm_selection')

    def test_response_validation_and_hard_timeout(self):
        grid = candidates()
        ranked = [{'pipeline': grid[0], 'metrics': {'rmse': 1.}}]
        for mode in ('invalid', 'outside', 'extra', 'json'):
            result = select_candidate(FakeClient(mode), grid[7:], ranked, 5)
            self.assertEqual(result['status'], 'failed')
        begin = time.monotonic()
        result = select_candidate(FakeClient('slow'), grid[7:], ranked, .5)
        self.assertEqual(result['error_type'], 'TimeoutError')
        self.assertLess(time.monotonic() - begin, 4)

    def test_invalid_controls_rejected_before_fit(self):
        for kwargs in ({'max_llm_calls': True}, {'max_call_seconds': float('nan')}):
            with self.assertRaises(ValueError):
                self.run_search(llm_client=FakeClient(), **kwargs)

    def test_real_guided_fits_complete_and_serialize(self):
        r = run_csv_regression_search(self.path, target_column='y', numeric_columns=['x'],
                                     strategy='llm_guided', llm_client=FakeClient(), max_evaluations=8)
        self.assertEqual(r['status'], 'completed')
        self.assertEqual(r['actual_model_calls'], 1)
        self.assertEqual(r['actual_fit_evaluations'], 8)
        self.assertEqual(r['result']['history'][-1]['operator'], 'llm_selection')
        json.dumps(r, allow_nan=False)
