import copy
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from backend.ai.ollama import OllamaClient, describe_ollama_configuration
from backend.ai.response_metadata import collect_response_metadata
from backend.evaluation import readiness_probe_v2_1 as p
from backend.evolution.discovery_v2_1 import digest


def fake_worker(path, dispatch_path, plan, deadline):
    p._write(path, {'offline_spawn': True})


class ProbeTests(unittest.TestCase):
    def setUp(self):
        self.client = OllamaClient('example:latest', generation_options={
            'temperature': 0, 'seed': 17, 'num_predict': 512, 'num_ctx': 8192})
        self.environment = p.m.current_search_environment()
        self.code = dict(git_metadata_status='available', working_tree_dirty=False, code_commit='fixture')
        self.reference = dict(protocol='model-snapshot-v2.1/1.0', status='metadata_observed',
            readiness_checked=False, actual_fits=0, actual_generation_calls=0,
            endpoint=self.client.base_url, configuration=describe_ollama_configuration(self.client),
            model_identity={'status': 'available', 'digest': 'a'*64, 'model_name': self.client.model},
            ollama_version='fixture', architecture='example', reported_context_length=32768,
            requested_context_length=8192, capabilities=['completion'], model_text_sha256={},
            environment=self.environment, implementation_sha256='b'*64,
            metadata_source_sha256='c'*64, code=self.code)
        self.reference['snapshot_sha256'] = digest(self.reference)
        for module, name, value in (
                (p.m, 'implementation_hash', 'b'*64), (p.m, '_source_hash', 'c'*64),
                (p.m, 'current_search_environment', self.environment),
                (p.m, 'collect_code_provenance', self.code), (p, '_source_hash', 'd'*64)):
            patcher = patch.object(module, name, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def perform(self, *, mode='pool', response=None, usage=None, snapshots=None):
        plan = p.prepare_probe(self.reference, mode=mode)
        raw = Mock()
        raw.model, raw.timeout_seconds, raw.generation_options = self.client.model, 60, self.client.generation_options
        if response is None:
            ident = next(iter(plan['fixture']['options']))
            response = json.dumps({'candidate_id': ident} if mode == 'pool' else plan['fixture']['options'][ident])
        raw.generate.return_value = response
        raw.last_response_metadata = collect_response_metadata('ollama', usage or dict(
            model=self.client.model, prompt_eval_count=1000, eval_count=80, done_reason='stop'))
        with patch.object(p.m, 'capture_snapshot', side_effect=snapshots or [self.reference, self.reference]):
            receipt = p._perform(plan, raw, deadline=time.monotonic()+60)
        return plan, raw, receipt

    def test_preparation_has_no_requests_and_explicit_synthetic_feedback(self):
        with patch.object(p.m, 'capture_snapshot') as capture, patch.object(OllamaClient, 'generate') as generate:
            a, b = p.prepare_probe(self.reference), p.prepare_probe(self.reference)
            self.assertEqual(a, b)
            self.assertEqual(a['reserved_calls'], 1)
            self.assertEqual(a['reserved_fits'], 0)
            self.assertIn('invented', a['fixture']['payload']['readiness_fixture_notice'])
            self.assertEqual(len(a['fixture']['payload']['feedback']), 5)
            capture.assert_not_called()
            generate.assert_not_called()

    def test_both_modes_pass_on_valid_responses_and_reported_usage(self):
        for mode in ('pool', 'proposal'):
            _, raw, receipt = self.perform(mode=mode)
            self.assertEqual(receipt['status'], 'passed_this_fixture')
            self.assertEqual(receipt['generation_attempts'], 1)
            self.assertEqual(receipt['actual_fits'], 0)
            raw.generate.assert_called_once()

    def test_invalid_response_is_one_failed_attempt_without_retry(self):
        _, raw, receipt = self.perform(response='{}')
        self.assertEqual(receipt['status'], 'probe_failed')
        self.assertEqual(receipt['reason'], 'response_shape')
        self.assertEqual(receipt['generation_attempts'], 1)
        raw.generate.assert_called_once()

    def test_usage_identity_truncation_and_context_margin_gate_pass(self):
        valid = dict(model=self.client.model, prompt_eval_count=1000, eval_count=80, done_reason='stop')
        for change in ({'prompt_eval_count': None}, {'model': 'other'}, {'done_reason': 'length'},
                       {'prompt_eval_count': 8000}, {'eval_count': 513}, {'eval_count': True}):
            _, _, receipt = self.perform(usage=valid | change)
            self.assertEqual(receipt['status'], 'probe_failed')

    def test_metadata_mismatch_starts_no_generation(self):
        changed = copy.deepcopy(self.reference)
        changed['model_identity']['digest'] = 'f'*64
        _, raw, receipt = self.perform(snapshots=[changed])
        self.assertEqual(receipt['generation_attempts'], 0)
        raw.generate.assert_not_called()

    def test_metadata_change_after_generation_blocks_pass(self):
        changed = copy.deepcopy(self.reference)
        changed['model_identity']['digest'] = 'f'*64
        _, raw, receipt = self.perform(snapshots=[self.reference, changed])
        self.assertEqual(receipt['status'], 'probe_failed')
        self.assertEqual(receipt['reason'], 'metadata_changed_after_call')
        raw.generate.assert_called_once()

    def test_dirty_code_and_changed_reference_are_rejected_before_reservation(self):
        with patch.object(p.m, 'collect_code_provenance', return_value=self.code | {'working_tree_dirty': True}):
            with self.assertRaises(ValueError):
                p.prepare_probe(self.reference)
        changed = copy.deepcopy(self.reference)
        changed['implementation_sha256'] = 'f'*64
        changed.pop('snapshot_sha256')
        changed['snapshot_sha256'] = digest(changed)
        with self.assertRaises(ValueError):
            p.prepare_probe(changed)

    def test_ledger_retains_one_call_and_refuses_repeat(self):
        plan, _, receipt = self.perform()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)/'probe'
            with patch.object(p, '_execute', return_value=receipt):
                outcome = p.run_reserved(root, plan)
                self.assertEqual(outcome['status'], 'completed')
                self.assertEqual(outcome['actual_calls'], 1)
                self.assertEqual(outcome['reserved_calls'], 1)
                with self.assertRaises(FileExistsError):
                    p.run_reserved(root, plan)

    def test_timeout_keeps_unknown_counts_and_full_reservation(self):
        plan = p.prepare_probe(self.reference)
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(p, '_execute', return_value=None):
                outcome = p.run_reserved(Path(directory)/'probe', plan)
        self.assertEqual(outcome['status'], 'inconclusive')
        self.assertIsNone(outcome['actual_calls'])
        self.assertEqual(outcome['reserved_calls'], 1)

    def test_dispatch_marker_precedes_call_and_cap_blocks_second(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'dispatch.json'
            raw = Mock()
            raw.generate.side_effect = lambda *a, **k: self.assertTrue(path.is_file())
            meter = p._Metered(raw, path)
            meter.generate('{}')
            with self.assertRaises(ValueError):
                meter.generate('{}')
            raw.generate.assert_called_once()

    def test_spawned_worker_returns_file_without_network(self):
        with tempfile.TemporaryDirectory() as directory:
            result = p._execute(Path(directory)/'receipt.json', Path(directory)/'dispatch.json',
                                {'timeout_seconds': 20}, worker=fake_worker)
        self.assertEqual(result, {'offline_spawn': True})

    def test_rehashed_false_pass_or_false_usage_is_rejected(self):
        plan, _, receipt = self.perform()
        for change in ({'generation_attempts': 0}, {'decision': None}, {'before': None}):
            altered = copy.deepcopy(receipt)
            altered.update(change)
            altered.pop('receipt_sha256')
            altered['receipt_sha256'] = digest(altered)
            with self.assertRaises((ValueError, TypeError, KeyError)):
                p._validate_receipt(altered, plan)

    def test_parent_process_timeout_is_reaped_without_network(self):
        process = Mock()
        process.pid = 123
        process.is_alive.side_effect = [True, True, False, False]
        plan = {'timeout_seconds': .001}
        with patch.object(p.mp, 'get_context') as context:
            context.return_value.Process.return_value = process
            self.assertIsNone(p._execute('unused.json', 'unused-dispatch.json', plan))
        process.terminate.assert_called_once()
        process.close.assert_called_once()


if __name__ == '__main__':
    unittest.main()
