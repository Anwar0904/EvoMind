import json
import time
import unittest
from unittest.mock import Mock, patch

from sklearn.datasets import load_iris
from backend.evolution import discovery_v2 as d
from backend.evolution.guidance_request_v2 import request_candidate
from backend.evaluation import bounded_research_v2 as bounded
from backend.evaluation.research_variants_v2 import run_variant


class RequestTests(unittest.TestCase):
    def setUp(self):
        self.grid = d.search_space()
        self.ident = d.digest(self.grid[0])
        self.options = {self.ident: self.grid[0]}

    def request(self, response, **changes):
        client = Mock()
        client.generate.return_value = response
        args = dict(mode='pool', timeout_seconds=10, max_request_bytes=24000)
        args.update(changes)
        proposed, decision = request_candidate(client, {'test': 'context'}, {'type': 'object'},
            self.options, set(), self.grid, **args)
        return proposed, decision, client

    def test_exact_byte_boundary_includes_schema_and_escaping(self):
        reply = json.dumps({'candidate_id': self.ident})
        _, measured, _ = self.request(reply)
        size = measured['request_bytes']
        prompt = json.dumps({'test': 'context'}, sort_keys=True, separators=(',', ':'), allow_nan=False)
        expected = json.dumps({'prompt': prompt, 'schema': {'type': 'object'}},
                              sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')
        self.assertEqual(size, len(expected))
        self.assertGreater(size, len(prompt.encode('utf-8')))
        proposed, allowed, _ = self.request(reply, max_request_bytes=size)
        self.assertEqual(proposed, self.grid[0])
        self.assertTrue(allowed['provider_called'])
        proposed, denied, client = self.request(reply, max_request_bytes=size-1)
        self.assertIsNone(proposed)
        self.assertEqual(denied['reason'], 'request_too_large')
        self.assertFalse(denied['provider_called'])
        client.generate.assert_not_called()

    def test_json_rejection_reasons_and_response_bounds(self):
        for reply, reason in (('```json\n{}\n```', 'invalid_json'),
                ('{"candidate_id":"a","candidate_id":"b"}', 'duplicate_json_keys'),
                ('{"candidate_id":NaN}', 'nonfinite_json'),
                ('[]', 'response_shape'), ('{"candidate_id":3}', 'candidate_id_type'),
                ('{"candidate_id":"unknown"}', 'candidate_not_in_pool'),
                ('x'*8193, 'response_too_large'), (None, 'response_type'),
                ('\ud800', 'response_encoding')):
            proposed, decision, client = self.request(reply)
            self.assertIsNone(proposed)
            self.assertEqual(decision['reason'], reason)
            self.assertTrue(decision['provider_called'])
            client.generate.assert_called_once()

    def test_repeat_and_outside_space_are_distinct(self):
        client = Mock()
        client.generate.return_value = json.dumps(self.grid[0])
        _, decision = request_candidate(client, {}, {}, {}, {self.ident}, self.grid,
            mode='proposal', timeout_seconds=10, max_request_bytes=24000)
        self.assertEqual(decision['reason'], 'repeated_configuration')
        outside = dict(self.grid[0], model='unknown')
        _, decision, _ = self.request(json.dumps(outside), mode='proposal')
        self.assertEqual(decision['reason'], 'outside_search_space')

    def test_provider_error_is_one_call_and_records_no_raw_message(self):
        client = Mock()
        client.generate.side_effect = RuntimeError('SECRET_MESSAGE')
        _, decision = request_candidate(client, {}, {}, self.options, set(), self.grid,
            mode='pool', timeout_seconds=10, max_request_bytes=24000)
        self.assertEqual(decision['reason'], 'provider_error')
        self.assertTrue(decision['provider_called'])
        self.assertNotIn('SECRET_MESSAGE', json.dumps(decision))
        client.generate.assert_called_once()

    def test_expired_deadline_starts_no_call(self):
        _, decision, client = self.request('{}', deadline_at=time.monotonic()-.1)
        self.assertEqual(decision['reason'], 'search_deadline')
        client.generate.assert_not_called()

    def test_valid_proposal_returns_independent_snapshot(self):
        proposed, decision, _ = self.request(json.dumps(self.grid[0]), mode='proposal')
        self.assertEqual(decision['status'], 'accepted')
        self.assertEqual(decision['reason'], 'valid_unseen_configuration')
        proposed['parameters']['C'] = 999
        self.assertNotEqual(proposed, self.grid[0])

    def test_skipped_requests_keep_evolution_budget_and_zero_call_audit(self):
        data = load_iris(as_frame=True)
        controls = dict(numeric_columns=list(data.data), categorical_columns=[],
                        folds=3, max_fits=24, max_calls=1, fit_timeout_seconds=1,
                        max_request_bytes=1)
        for mode in ('pool', 'proposal'):
            client = Mock()
            with patch('backend.evaluation.fold_worker_v2.evaluate_fold', return_value={
                    'status': 'completed', 'score': .5, 'converged': True}):
                result = run_variant(data.data, data.target, variant=mode+'_with_feedback',
                                     client=client, **controls)
            self.assertEqual(result['actual_fits'], 24)
            self.assertEqual(result['actual_calls'], 0)
            self.assertEqual(result['llm_call_audit'], [])
            self.assertEqual(len(result['decisions']), 2)
            self.assertTrue(all(r['reason'] == 'request_too_large' for r in result['decisions']))
            client.generate.assert_not_called()

    def test_invalid_limits_are_rejected_and_frozen_in_plan(self):
        data = load_iris(as_frame=True)
        controls = dict(numeric_columns=list(data.data), categorical_columns=[], max_fits=15)
        plan = bounded.build_plan(data.data, data.target, variant='evolution', **controls)
        self.assertEqual(plan['controls']['max_request_bytes'], 24000)
        for value in (0, True, 1.5, 1048577):
            with self.assertRaises(ValueError):
                bounded.build_plan(data.data, data.target, variant='evolution',
                                   max_request_bytes=value, **controls)


if __name__ == '__main__':
    unittest.main()
