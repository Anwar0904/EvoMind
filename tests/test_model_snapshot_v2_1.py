import copy
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import URLError

from backend.ai.ollama import OllamaClient
from backend.evaluation import model_snapshot_v2_1 as m
from scripts.capture_model_snapshot_v2_1 import main


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        self.client = OllamaClient('example:latest', timeout_seconds=30, generation_options={
            'temperature': 0, 'seed': 17, 'num_predict': 512, 'num_ctx': 8192})
        self.details = dict(format='gguf', family='example', parameter_size='3B', quantization_level='Q4_K_M')
        self.tags = {'models': [dict(name='example:latest', model='example:latest', digest='a'*64,
                                    details=self.details)]}
        self.show = dict(details=self.details, model_info={'general.architecture': 'example',
                        'example.context_length': 32768}, capabilities=['completion'],
                        template='SECRET_TEMPLATE', system='SECRET_SYSTEM', parameters='num_ctx 8192')
        self.messages = [self.tags, {'version': '0.34.3'}, self.show, self.tags]
        for name, value in (
                ('collect_code_provenance', dict(code_commit='fixture', working_tree_dirty=False,
                                                git_metadata_status='available')),
                ('current_search_environment', {'python': 'fixture'}),
                ('implementation_hash', 'b'*64), ('_source_hash', 'c'*64)):
            patcher = patch.object(m, name, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = patch.object(OllamaClient, 'generate', side_effect=AssertionError('no generation'))
        self.generate = patcher.start()
        self.addCleanup(patcher.stop)

    def capture(self, messages=None):
        payloads = self.messages if messages is None else messages
        responses = [io.BytesIO(json.dumps(v).encode()) for v in payloads]
        with patch.object(m, 'urlopen', side_effect=responses) as opener:
            result = m.capture_snapshot(self.client)
        self.generate.assert_not_called()
        return result, opener

    def test_metadata_endpoints_settings_and_zero_execution(self):
        result, opener = self.capture()
        requests = [call.args[0] for call in opener.call_args_list]
        self.assertEqual([r.full_url.rsplit('/', 1)[-1] for r in requests], ['tags', 'version', 'show', 'tags'])
        self.assertEqual([r.get_method() for r in requests], ['GET', 'GET', 'POST', 'GET'])
        self.assertEqual(json.loads(requests[2].data), {'model': 'example:latest'})
        self.assertEqual(result['model_identity']['digest'], 'a'*64)
        self.assertEqual(result['requested_context_length'], 8192)
        self.assertEqual(result['reported_context_length'], 32768)
        self.assertFalse(result['readiness_checked'])
        self.assertEqual(result['actual_generation_calls'], 0)
        self.assertEqual(result['actual_fits'], 0)
        for secret in ('SECRET_TEMPLATE', 'SECRET_SYSTEM'):
            self.assertNotIn(secret, json.dumps(result))
        self.assertEqual(result['configuration']['generation_options_requested'], self.client.generation_options)

    def test_missing_ambiguous_and_changed_model_are_rejected(self):
        ambiguous = {'models': self.tags['models']*2}
        changed = copy.deepcopy(self.tags)
        changed['models'][0]['digest'] = 'd'*64
        for messages in ([{'models': []}], [ambiguous], self.messages[:3]+[changed]):
            with self.assertRaises(ValueError):
                self.capture(messages)

    def test_invalid_context_or_endpoint_disagreement_is_rejected(self):
        for change in ({'model_info': {'general.architecture': 'example', 'example.context_length': True}},
                       {'model_info': {'general.architecture': 'example', 'example.context_length': 4096}},
                       {'details': self.details | {'quantization_level': 'Q8_0'}},
                       {'capabilities': 'completion'}, {'template': 3}):
            with self.assertRaises(ValueError):
                self.capture(self.messages[:2]+[self.show | change]+self.messages[3:])

    def test_unknown_context_is_explicit_and_not_readiness(self):
        show = self.show | {'model_info': {'general.architecture': 'example'}}
        result, _ = self.capture(self.messages[:2]+[show]+self.messages[3:])
        self.assertIsNone(result['reported_context_length'])
        self.assertEqual(result['context_metadata_status'], 'not_observed')
        self.assertFalse(result['readiness_checked'])

    def test_bad_controls_start_no_network_request(self):
        with patch.object(m, 'urlopen') as opener:
            for limit in (True, 0, float('inf'), 61):
                with self.assertRaises(ValueError):
                    m.capture_snapshot(self.client, metadata_timeout_seconds=limit)
            with self.assertRaises(ValueError):
                m.capture_snapshot(OllamaClient('example', generation_options={'num_ctx': 8192}))
            opener.assert_not_called()

    def test_metadata_size_duplicate_keys_and_nonfinite_json_are_rejected(self):
        for raw in (b'x'*(m.MAX_METADATA_BYTES+1), b'{"models":[],"models":[]}',
                    b'{"models":NaN}', b'[]', b'not-json'):
            with patch.object(m, 'urlopen', return_value=io.BytesIO(raw)), self.assertRaises(ValueError):
                m.capture_snapshot(self.client)

    def test_failure_does_not_retry_or_generate(self):
        with patch.object(m, 'urlopen', side_effect=URLError('fixture')) as opener:
            with self.assertRaises(URLError):
                m.capture_snapshot(self.client)
            opener.assert_called_once()
        self.generate.assert_not_called()

    def test_expired_deadline_starts_no_request(self):
        with patch.object(m.time, 'monotonic', side_effect=[100., 121.]), patch.object(m, 'urlopen') as opener:
            with self.assertRaises(TimeoutError):
                m.capture_snapshot(self.client)
            opener.assert_not_called()

    def test_changed_code_or_settings_during_capture_is_rejected(self):
        with patch.object(m, 'implementation_hash', side_effect=['b'*64, 'd'*64]), self.assertRaises(ValueError):
            self.capture()
        configuration = m.describe_ollama_configuration(self.client)
        changed = copy.deepcopy(configuration)
        changed['generation_options_requested']['temperature'] = .7
        with patch.object(m, 'describe_ollama_configuration', side_effect=[configuration, changed]), self.assertRaises(ValueError):
            self.capture()

    def test_exclusive_save_roundtrip_and_hash_checks(self):
        result, _ = self.capture()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'snapshot.json'
            m.save_snapshot(path, result)
            self.assertEqual(json.loads(path.read_text()), result)
            with self.assertRaises(FileExistsError):
                m.save_snapshot(path, result)
            changed = copy.deepcopy(result)
            changed['actual_generation_calls'] = 1
            with self.assertRaises(ValueError):
                m.save_snapshot(Path(directory)/'bad.json', changed)
            changed.pop('snapshot_sha256')
            changed['snapshot_sha256'] = m.digest(changed)
            with self.assertRaises(ValueError):
                m.save_snapshot(Path(directory)/'bad.json', changed)

    def test_cli_dirty_checkout_starts_no_metadata(self):
        with patch('scripts.capture_model_snapshot_v2_1.Path.cwd', return_value=m.ROOT), \
             patch('scripts.capture_model_snapshot_v2_1.subprocess.check_output', return_value=' M fixture'), \
             patch('scripts.capture_model_snapshot_v2_1.capture_snapshot') as capture:
            with self.assertRaises(SystemExit):
                main([])
            capture.assert_not_called()


if __name__ == '__main__':
    unittest.main()
