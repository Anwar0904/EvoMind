"""Real final fits, replay protection, and failure admission contracts."""
import os
import sys
import unittest
from unittest.mock import patch

import test_csv_search_api as helpers
from backend.api.routes.final_evaluation import router, receipt_root
from backend.jobs.csv_search import lock, read_json, write_json
from backend.jobs.search_worker import consume
from backend.jobs.final_evaluation import submit, inputs


@unittest.skipIf(os.name == 'nt', 'Requires POSIX process groups')
class FinalEvaluationTests(unittest.TestCase):
    fixture = helpers.CSVSearchAPITests.fixture
    submit_search = helpers.CSVSearchAPITests.submit

    def setUp(self):
        helpers.CSVSearchAPITests.setUp(self)
        self.receipts = self.root / 'evaluations'
        self.client.app.include_router(router, prefix='/api/v1')
        self.client.app.dependency_overrides[receipt_root] = lambda: self.receipts

    def url(self):
        return '/api/v1/searches/' + self.body['request_id'] + '/final-evaluation'

    def ready(self, task='regression'):
        self.fixture(task)
        self.assertEqual(self.submit_search().status_code, 202)
        consume(self.jobs, once=True)
        self.directory = self.jobs / self.body['request_id']
        self.assertEqual(read_json(self.directory / 'status.json')['status'], 'completed')

    def test_confirmation_and_pending(self):
        self.fixture()
        for body in ({}, {'confirmed': False}, {'confirmed': 1}, {'confirmed': 'true'},
                     {'confirmed': True, 'pipeline': {}}, {'confirmed': True, 'timeout': 600}):
            self.assertEqual(self.client.post(self.url(), json=body).status_code, 422)
        self.assertEqual(self.client.get(self.url()).status_code, 404)
        self.submit_search()
        self.assertEqual(self.client.post(self.url(), json={'confirmed': True}).status_code, 409)
        self.assertFalse(list(self.jobs.glob('*/final-attempt.json')))

    def test_real_final_receipts_replay_and_corruption(self):
        for task in ('classification', 'regression'):
            with self.subTest(task=task):
                self.ready(task)
                original = (self.directory / 'report.json').read_bytes()
                self.assertEqual(self.client.get(self.url()).json()['status'], 'not_started')
                with lock(self.receipts / '.api-final.lock'):
                    self.assertEqual(self.client.post(self.url(), json={'confirmed': True}).status_code, 409)
                response = self.client.post(self.url(), json={'confirmed': True})
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(response.json()['status'], 'completed', response.text)
                self.assertEqual(response.json()['actual_final_fit_evaluations'], 1)
                self.assertEqual(response.headers['cache-control'], 'no-store')
                self.assertNotIn(str(self.root), response.text)
                with patch('backend.jobs.final_evaluation.subprocess.Popen', side_effect=AssertionError('No repeated fit')):
                    self.assertEqual(self.client.post(self.url(), json={'confirmed': True}).json(), response.json())
                    self.assertEqual(self.client.get(self.url()).json(), response.json())
                    # Recover a published receipt even if API journal publication was interrupted.
                    (self.directory / 'final-attempt.json').unlink()
                    self.assertEqual(self.client.post(self.url(), json={'confirmed': True}).json(), response.json())
                self.assertEqual((self.directory / 'report.json').read_bytes(), original)
                path = inputs(self.directory, self.receipts)[-1]
                receipt = read_json(path)
                original_receipt = dict(receipt)
                for state in ('started', 'failed'):
                    receipt = {**original_receipt, 'status': state}
                    write_json(path, receipt)
                    with patch('backend.jobs.final_evaluation.subprocess.Popen', side_effect=AssertionError('No retry')):
                        self.assertEqual(self.client.post(self.url(), json={'confirmed': True}).json()['status'], 'blocked')
                receipt = dict(original_receipt)
                receipt['source_search_sha256'] = '0' * 64
                write_json(path, receipt)
                self.assertEqual(self.client.post(self.url(), json={'confirmed': True}).json()['status'], 'blocked')
                path.write_text('{broken')
                self.assertEqual(self.client.get(self.url()).status_code, 503)
                path.unlink()
                path.symlink_to(self.directory / 'report.json')
                self.assertEqual(self.client.post(self.url(), json={'confirmed': True}).status_code, 503)
                path.unlink()

    def test_failure_timeout_and_changed_source_never_retry(self):
        self.ready()
        source = self.directory / 'source.csv'
        raw = source.read_bytes()
        source.write_bytes(raw + b'\n')
        self.assertEqual(self.client.post(self.url(), json={'confirmed': True}).status_code, 503)
        self.assertFalse((self.directory / 'final-attempt.json').exists())
        source.write_bytes(raw)
        with patch('backend.jobs.final_evaluation.WALL_TIMEOUT', 0.1):
            outcome = submit(self.directory, self.receipts, [sys.executable, '-c', 'import time; time.sleep(10)'])
        self.assertEqual(outcome['status'], 'timed_out')
        with patch('backend.jobs.final_evaluation.subprocess.Popen', side_effect=AssertionError('No retry')):
            self.assertEqual(self.client.post(self.url(), json={'confirmed': True}).json()['status'], 'timed_out')
        state = read_json(self.directory / 'final-attempt.json')
        state['status'] = 'reserved'
        write_json(self.directory / 'final-attempt.json', state)
        with patch('backend.jobs.final_evaluation.subprocess.Popen', side_effect=AssertionError('No retry after interruption')):
            self.assertEqual(self.client.post(self.url(), json={'confirmed': True}).json()['status'], 'reserved')
        # A separate completed job whose worker cannot start also consumes its API attempt.
        self.ready('classification')
        outcome = submit(self.directory, self.receipts, ['/missing/final-worker'])
        self.assertEqual(outcome['status'], 'failed')
        self.assertIsNone(outcome['actual_final_fit_evaluations'])
