"""Real export/download and durable admission contracts."""
import hashlib
import os
import sys
import unittest
from unittest.mock import patch

import test_csv_final_evaluation_api as final_helpers
from backend.api.routes.model_export import router
from backend.jobs.csv_search import lock, read_json, write_json
from backend.jobs.final_evaluation import inputs
from backend.jobs.model_export import submit


@unittest.skipIf(os.name == 'nt', 'Requires POSIX process groups')
class ModelExportTests(unittest.TestCase):
    fixture = final_helpers.FinalEvaluationTests.fixture
    submit_search = final_helpers.FinalEvaluationTests.submit_search
    ready = final_helpers.FinalEvaluationTests.ready

    def setUp(self):
        final_helpers.FinalEvaluationTests.setUp(self)
        self.client.app.include_router(router, prefix='/api/v1')

    def url(self):
        return '/api/v1/searches/' + self.body['request_id'] + '/model-export'

    def finalized(self, task='regression'):
        self.ready(task)
        self.assertEqual(self.client.post(self.url(), json={'confirmed': True}).status_code, 409)
        self.assertFalse((self.directory / 'export-attempt.json').exists())
        result = self.client.post(self.url().replace('model-export', 'final-evaluation'), json={'confirmed': True})
        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual(result.json()['status'], 'completed', result.text)

    def test_confirmation_unknown_and_pending(self):
        self.fixture()
        for body in ({}, {'confirmed': False}, {'confirmed': 1}, {'confirmed': 'true'},
                     {'confirmed': True, 'output': '/tmp/model.zip'}, {'confirmed': True, 'timeout': 600}):
            self.assertEqual(self.client.post(self.url(), json=body).status_code, 422)
        self.assertEqual(self.client.get(self.url()).status_code, 404)
        self.assertEqual(self.client.get('/api/v1/searches/not-a-uuid/model-export').status_code, 422)
        self.submit_search()
        for method, suffix in (('get', ''), ('get', '/download'), ('post', '')):
            response = getattr(self.client, method)(self.url() + suffix, **({'json': {'confirmed': True}} if method == 'post' else {}))
            self.assertEqual(response.status_code, 409)
        self.assertFalse(list(self.jobs.glob('*/export-attempt.json')))

    def test_real_exports_download_replay_and_corruption(self):
        for task in ('classification', 'regression'):
            with self.subTest(task=task):
                self.finalized(task)
                receipt_path = inputs(self.directory, self.receipts)[-1]
                originals = {p: p.read_bytes() for p in (receipt_path, self.directory / 'report.json', self.directory / 'source.csv')}
                self.assertEqual(self.client.get(self.url()).json()['status'], 'not_started')
                self.assertEqual(self.client.get(self.url() + '/download').status_code, 409)
                with lock(self.jobs / '.api-export.lock'):
                    self.assertEqual(self.client.post(self.url(), json={'confirmed': True}).status_code, 409)
                response = self.client.post(self.url(), json={'confirmed': True})
                self.assertEqual(response.status_code, 200, response.text)
                state = response.json()
                self.assertEqual(state['status'], 'completed', response.text)
                self.assertEqual(state['actual_export_fit_evaluations'], 1)
                self.assertEqual(state['actual_model_calls'], 0)
                self.assertFalse(state['test_rescored'])
                self.assertFalse(state['promotion_allowed'])
                self.assertIsNone(state['refit_model_test_metrics'])
                self.assertNotIn(str(self.root), response.text)
                bundle = self.directory / 'model-export.zip'
                raw = bundle.read_bytes()
                with patch('backend.jobs.model_export.subprocess.Popen', side_effect=AssertionError('No repeated fit')):
                    self.assertEqual(self.client.post(self.url(), json={'confirmed': True}).json(), state)
                    self.assertEqual(self.client.get(self.url()).json(), state)
                    downloaded = self.client.get(state['download_url'])
                    self.assertEqual(downloaded.content, raw)
                    self.assertEqual(downloaded.headers['x-artifact-sha256'], hashlib.sha256(raw).hexdigest())
                    self.assertEqual(downloaded.headers['cache-control'], 'no-store')
                    self.assertEqual(downloaded.headers['content-type'], 'application/zip')
                    journal = self.directory / 'export-attempt.json'
                    saved = read_json(journal)
                    write_json(journal, {**saved, 'status': 'reserved'})
                    self.assertEqual(self.client.post(self.url(), json={'confirmed': True}).json(), state)
                    write_json(journal, saved)
                    for p, original in originals.items():
                        self.assertEqual(p.read_bytes(), original)
                    bundle.write_bytes(b'not a zip')
                    self.assertEqual(self.client.get(self.url() + '/download').status_code, 503)
                    bundle.unlink()
                    bundle.symlink_to(receipt_path)
                    self.assertEqual(self.client.get(self.url()).status_code, 503)
                    bundle.unlink()
                    bundle.write_bytes(raw)
                    receipt_path.write_text('{broken')
                    self.assertEqual(self.client.post(self.url(), json={'confirmed': True}).status_code, 503)
                    receipt_path.write_bytes(originals[receipt_path])
                    source = self.directory / 'source.csv'
                    source.write_bytes(originals[source] + b'\n')
                    self.assertEqual(self.client.get(self.url() + '/download').status_code, 503)
                    source.write_bytes(originals[source])
                    journal.unlink()
                    self.assertEqual(self.client.post(self.url(), json={'confirmed': True}).status_code, 503)

    def test_failure_timeout_and_interruption_never_retry(self):
        self.finalized()
        with patch('backend.jobs.model_export.WALL_TIMEOUT', 0.1):
            result = submit(self.directory, self.receipts, [sys.executable, '-c', 'import time; time.sleep(10)'])
        self.assertEqual(result['status'], 'timed_out')
        journal = self.directory / 'export-attempt.json'
        saved = read_json(journal)
        with patch('backend.jobs.model_export.subprocess.Popen', side_effect=AssertionError('No retry')):
            for status in ('timed_out', 'reserved', 'failed', 'finished'):
                write_json(journal, {**saved, 'status': status})
                result = self.client.post(self.url(), json={'confirmed': True}).json()
                self.assertEqual(result['status'], 'failed' if status == 'finished' else status)
                self.assertIsNone(result['actual_export_fit_evaluations'])
                self.assertEqual(self.client.get(self.url() + '/download').status_code, 409)
        self.finalized('classification')
        result = submit(self.directory, self.receipts, ['/missing/export-worker'])
        self.assertEqual(result['status'], 'failed')
        self.assertFalse(result['model_exported'])
