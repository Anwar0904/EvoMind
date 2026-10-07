import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from sklearn.datasets import load_iris
from backend.evolution import discovery_v2 as d
from backend.evaluation import bounded_research_v2 as bounded
from backend.evaluation.research_variants_v2 import VARIANTS, run_variant
from backend.evaluation.result_validation_v2 import validate_result


class Client:
    def generate(self, prompt, **kwargs):
        payload = json.loads(prompt)
        if 'candidates' in payload:
            return json.dumps({'candidate_id': next(iter(payload['candidates']))})
        return json.dumps(next(s for s in d.search_space() if d.digest(s) not in payload['excluded_ids']))


class ResultValidationTests(unittest.TestCase):
    def setUp(self):
        data = load_iris(as_frame=True)
        self.X, self.y = data.data, data.target
        self.controls = dict(numeric_columns=list(self.X), categorical_columns=[], seed=17,
                             folds=3, max_fits=48, max_calls=2, fit_timeout_seconds=1)
        self.fold = dict(status='completed', score=.5, converged=True)

    def run_arm(self, variant='pool_with_feedback', **overrides):
        controls = self.controls | overrides
        client = Client() if VARIANTS[variant][0] in {'pool', 'proposal'} else None
        with patch('backend.evaluation.fold_worker_v2.evaluate_fold', return_value=self.fold):
            result = run_variant(self.X, self.y, variant=variant, client=client, **controls)
        return result, controls

    def reject(self, original, change, *, variant='pool_with_feedback', controls=None):
        result = copy.deepcopy(original)
        change(result)
        result.pop('result_sha256')
        result['result_sha256'] = d.digest(result)
        with self.assertRaises(ValueError):
            validate_result(result, self.X, self.y, variant=variant, controls=controls or self.controls)

    def test_all_six_arms_replay_without_mutating_results_or_inputs(self):
        before = self.X.copy(deep=True)
        for variant in VARIANTS:
            result, controls = self.run_arm(variant)
            snapshot = copy.deepcopy(result)
            with patch('backend.evaluation.fold_worker_v2.evaluate_fold', side_effect=AssertionError('no fit')):
                self.assertTrue(validate_result(result, self.X, self.y, variant=variant, controls=controls))
            self.assertEqual(result, snapshot)
        self.assertTrue(self.X.equals(before))

    def test_rehashed_identity_and_duplicate_records_are_rejected(self):
        result, _ = self.run_arm()
        self.reject(result, lambda r: r['records'][0].update(candidate_id='f'*64))
        self.reject(result, lambda r: r['records'].append(copy.deepcopy(r['records'][0])))

    def test_rehashed_fold_statistics_and_eligibility_are_rejected(self):
        result, _ = self.run_arm()
        for change in ({'mean_f1': .9}, {'fold_std': .2}, {'fold_scores': [2., .5, .5]},
                       {'converged': False}, {'errors': ['RuntimeError']}, {'fold_attempts': 2}):
            self.reject(result, lambda r, change=change: r['records'][0].update(change))

    def test_strict_totals_and_variant_controls_are_rejected(self):
        result, _ = self.run_arm()
        for update in ({'actual_fits': 47}, {'actual_calls': True}, {'max_calls': 3},
                       {'measured_feedback': False}, {'mode': 'proposal'}, {'seed': 23}):
            self.reject(result, lambda r, update=update: r.update(update))

    def test_lineage_operator_generation_and_schedule_are_replayed(self):
        result, _ = self.run_arm()
        for change in ({'parent_ids': ['f'*64]}, {'generation': 99},
                       {'origin': 'warm_start'}, {'search_attempt': 99}):
            self.reject(result, lambda r, change=change: r['records'][6].update(change))
        self.reject(result, lambda r: r['records'][0].update(pipeline=copy.deepcopy(d.search_space()[0])))

    def test_winner_population_and_stop_reason_are_checked(self):
        result, _ = self.run_arm()
        self.reject(result, lambda r: r.update(best=None))
        self.reject(result, lambda r: r.update(population_ids=[]))
        self.reject(result, lambda r: r.update(stop_reason='space_exhausted'))

    def test_prompt_audit_and_decision_linkage_are_checked(self):
        result, _ = self.run_arm()
        for change in ({'request_bytes': 1}, {'prompt_sha256': 'f'*64}, {'candidate_id': 'f'*64},
                       {'provider_called': False}, {'attempt': 1}):
            self.reject(result, lambda r, change=change: r['decisions'][0].update(change))
        self.reject(result, lambda r: r['llm_call_audit'][0].update(role='other_agent'))
        self.reject(result, lambda r: r['llm_call_audit'].pop())

    def test_changed_data_and_folds_are_rejected(self):
        result, _ = self.run_arm()
        changed = self.X.copy()
        changed.iloc[0, 0] += 1
        with self.assertRaises(ValueError):
            validate_result(result, changed, self.y, variant='pool_with_feedback', controls=self.controls)
        self.reject(result, lambda r: r.update(fold_sha256='f'*64))

    def test_deadline_after_accepted_call_keeps_unfitted_selection(self):
        clock = [100.]
        class SlowClient(Client):
            def generate(inner, prompt, **kwargs):
                response = super().generate(prompt, **kwargs)
                clock[0] = 300.
                return response
        with patch('backend.evolution.discovery_v2.time.monotonic', side_effect=lambda: clock[0]), \
             patch('backend.evaluation.fold_worker_v2.evaluate_fold', return_value=self.fold):
            result = run_variant(self.X, self.y, variant='pool_with_feedback', client=SlowClient(),
                                 deadline_at=200., **self.controls)
        self.assertEqual(result['actual_fits'], 15)
        self.assertEqual(result['actual_calls'], 1)
        self.assertEqual(len(result['records']), 5)
        self.assertTrue(validate_result(result, self.X, self.y, variant='pool_with_feedback', controls=self.controls))

    def test_partial_fold_deadline_is_valid_but_changed_charge_is_rejected(self):
        clock = [100.]
        def fold(*args, **kwargs):
            clock[0] = 300.
            return self.fold
        with patch('backend.evolution.discovery_v2.time.monotonic', side_effect=lambda: clock[0]), \
             patch('backend.evaluation.fold_worker_v2.evaluate_fold', side_effect=fold):
            result = run_variant(self.X, self.y, variant='evolution', deadline_at=200., **self.controls)
        self.assertEqual(result['actual_fits'], 1)
        self.assertEqual(result['records'][0]['errors'], ['SearchDeadline'])
        self.assertIsNone(result['best'])
        self.reject(result, lambda r: r['records'][0].update(fold_attempts=2), variant='evolution')

    def test_failed_and_nonconverged_folds_have_no_eligible_winner(self):
        for outcome in ({'status': 'failed', 'error_type': 'RuntimeError'},
                        {'status': 'completed', 'score': .5, 'converged': False}):
            with patch('backend.evaluation.fold_worker_v2.evaluate_fold', return_value=outcome):
                result = run_variant(self.X, self.y, variant='evolution', **self.controls)
            self.assertIsNone(result['best'])
            self.assertEqual(result['actual_fits'], 48)
            self.assertTrue(validate_result(result, self.X, self.y, variant='evolution', controls=self.controls))

    def test_oversize_skips_are_valid_and_false_dispatch_is_rejected(self):
        result, controls = self.run_arm(max_request_bytes=1)
        self.assertEqual(result['actual_calls'], 0)
        self.reject(result, lambda r: r['decisions'][0].update(reason='search_deadline'), controls=controls)
        self.reject(result, lambda r: r['decisions'][0].update(provider_called=True), controls=controls)

    def test_invalid_worker_result_retains_reservation_and_unknown_counts(self):
        controls = self.controls | {'max_fits': 15}
        result, _ = self.run_arm('evolution', max_fits=15)
        result['records'][0]['mean_f1'] = .9
        result.pop('result_sha256')
        result['result_sha256'] = d.digest(result)
        plan = bounded.build_plan(self.X, self.y, variant='evolution', **controls)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)/'ledger'
            bounded.create_ledger(root, [plan])
            with patch.object(bounded, '_execute', return_value={'status': 'completed', 'result': result}):
                outcome = bounded.execute_reserved(root, plan, self.X, self.y)
            self.assertEqual(outcome['status'], 'failed')
            self.assertEqual(outcome['reserved_fits'], 15)
            self.assertIsNone(outcome['actual_fits'])
            self.assertIsNone(outcome['actual_calls'])
            with self.assertRaises((ValueError, FileExistsError)):
                bounded.execute_reserved(root, plan, self.X, self.y)


if __name__ == '__main__':
    unittest.main()
