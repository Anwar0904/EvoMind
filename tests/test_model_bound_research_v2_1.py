import copy
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from sklearn.datasets import load_iris
from backend.evaluation import model_bound_research_v2_1 as w
from backend.evaluation import readiness_probe_v2_1 as p
from backend.evaluation.study_ledger import StudyLedger
from backend.evolution.discovery_v2_1 import digest
import test_readiness_probe_v2_1 as fixture


class ModelBoundTests(unittest.TestCase):
    def setUp(self):
        fixture.ProbeTests.setUp(self)
        self.bundle = {}
        for mode in ('pool', 'proposal'):
            plan, _, receipt = fixture.ProbeTests.perform(self, mode=mode)
            self.bundle[mode] = {'plan': plan, 'receipt': receipt}
        data = load_iris(as_frame=True)
        self.X, self.y = data.data, data.target
        self.controls = dict(numeric_columns=list(self.X), categorical_columns=[],
                             seed=17, folds=3, max_fits=21, max_calls=1)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)/'ledger'

    def plan(self, variant='pool_with_feedback', bundle=None, **changes):
        return w.build_plan(self.X, self.y, readiness=self.bundle if bundle is None else bundle,
                            variant=variant, **(self.controls | changes))

    def perform(self, plan, raw=None, snapshots=None):
        raw = Mock() if raw is None else raw
        raw.last_response_metadata = {'usage_status': 'unavailable', 'model_reported': self.client.model}
        raw.generate.side_effect = lambda prompt, **kwargs: json.dumps({
            'candidate_id': next(iter(json.loads(prompt)['candidates']))})
        with patch.object(w, 'OllamaClient', return_value=raw), \
                patch.object(w.m, 'capture_snapshot', side_effect=snapshots) if snapshots else patch.object(w.m, 'capture_snapshot', return_value=self.reference), \
                patch('backend.evaluation.fold_worker_v2.evaluate_fold', return_value={
                    'status': 'completed', 'score': .5, 'converged': True}):
            return w._perform(plan, self.X, self.y, time.monotonic()+60), raw

    def test_preparation_is_independent_and_starts_no_execution(self):
        with patch.object(w.m, 'capture_snapshot') as capture, patch.object(w, '_execute') as execute:
            a, b = self.plan(), self.plan()
            self.assertEqual(a, b)
            a['readiness']['pool']['receipt']['status'] = 'changed'
            self.assertEqual(self.bundle['pool']['receipt']['status'], 'passed_this_fixture')
            capture.assert_not_called()
            execute.assert_not_called()

    def test_missing_failed_or_tampered_receipts_are_rejected(self):
        for kind in ('missing', 'failed', 'tampered'):
            bundle = copy.deepcopy(self.bundle)
            if kind == 'missing':
                del bundle['proposal']
            elif kind == 'failed':
                bundle['proposal']['receipt']['status'] = 'probe_failed'
            else:
                bundle['pool']['receipt']['generation_attempts'] = 0
            with self.assertRaises(ValueError):
                self.plan(bundle=bundle)

    def test_dirty_source_and_timeout_override_are_rejected(self):
        with patch.object(w.m, 'collect_code_provenance', return_value=self.code | {'working_tree_dirty': True}):
            with self.assertRaises(ValueError):
                self.plan()
        with self.assertRaises(ValueError):
            self.plan(provider_timeout=12)

    def test_ledger_caps_and_exclusive_creation(self):
        plans = [self.plan(), self.plan('evolution')]
        ledger = w.create_ledger(self.root, plans)
        self.assertEqual(ledger.manifest['total_fit_cap'], 42)
        self.assertEqual(ledger.manifest['total_call_cap'], 1)
        with self.assertRaises(FileExistsError):
            w.create_ledger(self.root, plans)

    def test_real_search_with_fake_folds_links_model_checks_and_calls(self):
        plan = self.plan()
        message, raw = self.perform(plan)
        fits, calls = w._validate_message(message, plan, self.X, self.y)
        self.assertEqual((fits, calls), (21, 1))
        self.assertEqual(len(message['metadata_checks']), 4)
        raw.generate.assert_called_once()
        self.assertEqual(message['generation_audit'][0]['status'], 'returned')

    def test_non_llm_arm_starts_no_metadata_or_provider_request(self):
        plan = self.plan('evolution')
        with patch.object(w.m, 'capture_snapshot', side_effect=AssertionError('no metadata')):
            message, raw = self.perform(plan)
        self.assertEqual(message['metadata_checks'], [])
        self.assertEqual(message['generation_audit'], [])
        raw.generate.assert_not_called()
        self.assertEqual(w._validate_message(message, plan, self.X, self.y), (21, 0))

    def test_changed_metadata_before_search_starts_no_fit_or_generation(self):
        plan = self.plan()
        changed = copy.deepcopy(self.reference)
        changed['model_identity']['digest'] = 'e'*64
        changed['snapshot_sha256'] = digest({k:v for k,v in changed.items() if k != 'snapshot_sha256'})
        with patch.object(w.m, 'capture_snapshot', return_value=changed), patch.object(w, 'run_variant') as search:
            with self.assertRaises(ValueError):
                w._perform(plan, self.X, self.y, time.monotonic()+60)
            search.assert_not_called()

    def test_observed_change_after_generation_cannot_be_completed(self):
        plan = self.plan()
        changed = copy.deepcopy(self.reference)
        changed['ollama_version'] = 'changed'
        changed['snapshot_sha256'] = digest({k:v for k,v in changed.items() if k != 'snapshot_sha256'})
        raw = Mock()
        with self.assertRaises(ValueError):
            self.perform(plan, raw, [self.reference, self.reference, changed])
        raw.generate.assert_called_once()

    def test_rehashed_false_audit_or_snapshot_is_rejected(self):
        plan = self.plan()
        message, _ = self.perform(plan)
        for field in ('audit', 'snapshot'):
            changed = copy.deepcopy(message)
            if field == 'audit':
                changed['generation_audit'][0]['prompt_sha256'] = '0'*64
            else:
                changed['metadata_checks'][0]['model_identity']['digest'] = 'f'*64
            changed['message_sha256'] = digest({k:v for k,v in changed.items() if k != 'message_sha256'})
            with self.assertRaises(ValueError):
                w._validate_message(changed, plan, self.X, self.y)

    def test_timeout_retains_reservation_and_refuses_repeat(self):
        plan = self.plan()
        w.create_ledger(self.root, [plan])
        with patch.object(w, '_execute', return_value={'status': 'timed_out'}):
            outcome = w.execute_reserved(self.root, plan, self.X, self.y)
        self.assertEqual(outcome['status'], 'inconclusive')
        self.assertIsNone(outcome['actual_calls'])
        self.assertEqual(outcome['reserved_calls'], 1)
        with self.assertRaises((ValueError, FileExistsError)):
            w.execute_reserved(self.root, plan, self.X, self.y)

    def test_changed_data_is_rejected_before_claim(self):
        plan = self.plan()
        w.create_ledger(self.root, [plan])
        changed = self.X.copy()
        changed.iloc[0, 0] += 1
        with self.assertRaises(ValueError):
            w.execute_reserved(self.root, plan, changed, self.y)
        StudyLedger(self.root).check_available(plan['plan_sha256'])

    def test_failed_result_validation_retains_unknown_counts(self):
        plan = self.plan()
        w.create_ledger(self.root, [plan])
        message, _ = self.perform(plan)
        message['result']['actual_fits'] = 1
        message['message_sha256'] = digest({k:v for k,v in message.items() if k != 'message_sha256'})
        with patch.object(w, '_execute', return_value=message):
            outcome = w.execute_reserved(self.root, plan, self.X, self.y)
        self.assertEqual(outcome['status'], 'failed')
        self.assertIsNone(outcome['actual_fits'])
        self.assertEqual(outcome['reserved_fits'], 21)

    def test_load_links_receipts_to_completed_ledger_outcomes(self):
        root = Path(self.temp.name)/'readiness'
        for mode in ('pool', 'proposal'):
            item = self.bundle[mode]
            with patch.object(p, '_execute', return_value=item['receipt']):
                p.run_reserved(root/f'initial_{mode}_v1', item['plan'])
            p._write(root/f'initial_{mode}_v1'/'receipt.json', item['receipt'])
        self.assertEqual(w.load_readiness(root), self.bundle)
        ledger = StudyLedger(root/'initial_pool_v1')
        path = ledger._path(self.bundle['pool']['plan']['plan_sha256'], 'outcome')
        outcome = json.loads(path.read_text())
        outcome['status'] = 'failed'
        path.write_text(json.dumps(outcome))
        with self.assertRaises(ValueError):
            w.load_readiness(root)

    def test_expired_deadline_starts_no_metadata(self):
        plan = self.plan()
        client = w._BoundClient(Mock(), plan, time.monotonic()-1)
        with patch.object(w.m, 'capture_snapshot') as capture:
            with self.assertRaises(TimeoutError):
                client.generate('example')
            capture.assert_not_called()
        self.assertTrue(client.binding_failed)
        self.assertEqual(client.calls, [])


    def test_v2_reference_cannot_prepare_v21_probe(self):
        reference = copy.deepcopy(self.reference)
        reference['protocol'] = 'model-snapshot-v2/1.0'
        reference['snapshot_sha256'] = digest({k: v for k, v in reference.items() if k != 'snapshot_sha256'})
        with self.assertRaises(ValueError):
            p.prepare_probe(reference)

    def test_proposal_probe_uses_v21_novelty_context(self):
        from backend.evolution.novelty_v2_1 import proposal_novelty
        fixture = p._fixture('proposal')
        expected = proposal_novelty(fixture['grid'], fixture['known'])
        self.assertEqual({key: fixture['payload'][key] for key in expected}, expected)
        self.assertEqual(fixture['payload']['protocol'], 'discovery-v2.1')

    def test_rehashed_opportunity_budget_change_is_rejected(self):
        plan = self.plan('random_selection')
        plan['maximum_selection_opportunities'] += 1
        plan['search_plan']['maximum_selection_opportunities'] += 1
        for body in (plan['search_plan'], plan):
            body['plan_sha256'] = digest({k: v for k, v in body.items() if k != 'plan_sha256'})
        with self.assertRaises(ValueError):
            w.create_ledger(self.root, [plan])
        self.assertFalse(self.root.exists())

    def test_changed_generation_settings_block_search(self):
        plan = self.plan()
        changed = copy.deepcopy(self.reference)
        changed['configuration']['generation_options_requested']['temperature'] = .7
        changed['snapshot_sha256'] = digest({k: v for k, v in changed.items() if k != 'snapshot_sha256'})
        with patch.object(w.m, 'capture_snapshot', return_value=changed), patch.object(w, 'run_variant') as run:
            with self.assertRaises(ValueError):
                w._perform(plan, self.X, self.y, time.monotonic()+60)
            run.assert_not_called()

    def test_response_identity_mismatch_blocks_further_calls(self):
        plan = self.plan()
        raw = Mock()
        raw.last_response_metadata = {'model_reported': 'wrong-model'}
        client = w._BoundClient(raw, plan, time.monotonic()+60)
        with patch.object(w.m, 'capture_snapshot', return_value=self.reference):
            with self.assertRaises(ValueError):
                client.generate('fixture')
            with self.assertRaises(ValueError):
                client.generate('fixture')
        self.assertTrue(client.binding_failed)
        raw.generate.assert_called_once()

    def test_worker_checks_search_source_before_any_execution(self):
        plan = self.plan()
        with patch.object(w.b, 'implementation_hash', return_value='changed'), patch.object(w, 'run_variant') as run:
            with self.assertRaises(ValueError):
                w._perform(plan, self.X, self.y, time.monotonic()+60)
            run.assert_not_called()

    def test_nonguided_worker_checks_environment_after_search(self):
        plan = self.plan('evolution')
        with patch.object(w.b, 'current_search_environment', side_effect=[self.environment, {'changed': True}]), \
                patch.object(w, 'run_variant', return_value={}):
            with self.assertRaises(ValueError):
                w._perform(plan, self.X, self.y, time.monotonic()+60)

    def test_parent_rejects_rehashed_wrong_response_identity(self):
        plan = self.plan()
        message, _ = self.perform(plan)
        message['generation_audit'][0]['response_metadata']['model_reported'] = 'wrong-model'
        message['message_sha256'] = digest({k: v for k, v in message.items() if k != 'message_sha256'})
        with self.assertRaises(ValueError):
            w._validate_message(message, plan, self.X, self.y)



if __name__ == '__main__':
    unittest.main()
