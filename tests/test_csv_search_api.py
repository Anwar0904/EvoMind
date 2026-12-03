"""Route contracts, durable queue behavior, and real isolated engine execution."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
from uuid import uuid4

from fastapi import FastAPI
from fastapi.testclient import TestClient
from backend.api.routes.datasets import router as datasets, upload_root
from backend.api.routes.searches import router as searches, search_root
from backend.jobs.csv_search import lock, Busy, read_json, set_status
from backend.jobs.search_worker import consume, run_job, ROOT


@unittest.skipIf(os.name == 'nt', 'Local search worker requires POSIX process groups')
class CSVSearchAPITests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.uploads, self.jobs = self.root / 'uploads', self.root / 'jobs'
        app = FastAPI()
        app.include_router(datasets, prefix='/api/v1')
        app.include_router(searches, prefix='/api/v1')
        app.dependency_overrides[upload_root] = lambda: self.uploads
        app.dependency_overrides[search_root] = lambda: self.jobs
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def fixture(self, task='regression'):
        raw = ('x,category,y\n' + ''.join(
            f'{i},g{i%3},{2.3*i + (i%7)/10 if task == "regression" else ["low", "high"][i%2]}\n'
            for i in range(90))).encode()
        upload = self.client.post('/api/v1/datasets', content=raw, headers={'content-type': 'text/csv'}).json()
        self.identifier = upload['dataset_id']
        self.body = dict(request_id=str(uuid4()), confirmed=True, source_sha256=upload['sha256'],
                         target='y', task=task, metric='mae' if task == 'regression' else 'accuracy',
                         numeric_columns=['x'], max_evaluations=2, fit_timeout=20, search_timeout=60)
        return raw

    def submit(self, **changes):
        return self.client.post(f'/api/v1/datasets/{self.identifier}/searches', json={**self.body, **changes})

    def status(self):
        return self.client.get('/api/v1/searches/' + self.body['request_id'])

    def test_submission_snapshot_idempotency_and_delete(self):
        raw = self.fixture()
        self.assertEqual(self.submit().status_code, 202)
        directory = self.jobs / self.body['request_id']
        self.assertEqual((directory / 'source.csv').read_bytes(), raw)
        self.assertEqual(self.status().json()['status'], 'queued')
        self.assertIsNone(self.status().json()['actual_fit_evaluations'])
        self.client.delete('/api/v1/datasets/' + self.identifier)
        self.assertEqual(self.submit().status_code, 202)
        self.assertEqual(self.submit(metric='rmse').status_code, 409)
        self.assertEqual(len(list(self.jobs.glob('*/status.json'))), 1)
        self.assertNotIn(str(self.root), self.status().text)

    def test_explicit_confirmation_controls_and_unknown_fields(self):
        self.fixture()
        for change in [dict(confirmed=False), dict(confirmed=1), dict(task='auto'), dict(metric='accuracy'),
                       dict(strategy='llm_guided'), dict(provider='openai'), dict(max_evaluations=33),
                       dict(max_evaluations=True), dict(fit_timeout=61), dict(search_timeout=601),
                       dict(request_id='../bad'), dict(numeric_columns=['x', 'x']),
                       dict(numeric_columns=['y'])]:
            with self.subTest(change=change):
                self.assertEqual(self.submit(**change).status_code, 422)
        body = dict(self.body)
        del body['confirmed']
        self.assertEqual(self.client.post(f'/api/v1/datasets/{self.identifier}/searches', json=body).status_code, 422)
        self.assertFalse(list(self.jobs.glob('*/status.json')))

    def test_bad_source_and_invalid_development_start_no_job(self):
        self.fixture()
        self.assertEqual(self.submit(source_sha256='0'*64).status_code, 422)
        source = self.uploads / (self.identifier + '.csv')
        source.write_text('x,y\n1,2\n2,3\n')
        self.assertEqual(self.submit(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest()).status_code, 422)
        self.assertFalse(list(self.jobs.glob('*/status.json')))
        self.assertFalse(list(self.jobs.glob('.submit-*')))

    def test_queue_cap_and_busy_lock(self):
        self.fixture()
        with lock(self.jobs / '.admission.lock'):
            self.assertEqual(self.submit().status_code, 409)
        for _ in range(4):
            self.assertEqual(self.submit(request_id=str(uuid4())).status_code, 202)
        self.assertEqual(self.submit().status_code, 409)

    def test_unknown_and_symlink_jobs(self):
        self.fixture()
        self.assertEqual(self.status().status_code, 404)
        self.assertEqual(self.client.get('/api/v1/searches/not-a-uuid').status_code, 422)
        self.jobs.mkdir()
        try:
            (self.jobs / self.body['request_id']).symlink_to(self.uploads, target_is_directory=True)
        except OSError:
            self.skipTest('Symlinks unavailable')
        self.assertEqual(self.status().status_code, 404)

    def test_real_classification_and_regression_workers(self):
        for task in ('classification', 'regression'):
            with self.subTest(task=task):
                self.fixture(task)
                if task == 'classification':
                    self.body['strategy'] = 'random'
                self.assertEqual(self.submit().status_code, 202)
                consume(self.jobs, once=True)
                status = self.status().json()
                self.assertEqual(status['status'], 'completed', status)
                self.assertEqual(status['actual_fit_evaluations'], 2)
                self.assertEqual(status['actual_model_calls'], 0)
                report = read_json(self.jobs / self.body['request_id'] / 'report.json')
                self.assertEqual(report['reserved_test_evaluation'], 'not_performed')
                self.assertEqual(report['selection_metric'], self.body['metric'])
                self.assertIn('code_provenance', report)
                self.assertIn('search_environment', report)
                before = self.status().content
                consume(self.jobs, once=True)
                self.assertEqual(before, self.status().content)

    def test_timeout_and_start_failure_never_retry(self):
        self.fixture()
        self.assertEqual(self.submit(search_timeout=1).status_code, 202)
        directory = self.jobs / self.body['request_id']
        started = time.monotonic()
        run_job(directory, [sys.executable, '-c', 'import time; time.sleep(30)'])
        self.assertLess(time.monotonic() - started, 12)
        self.assertEqual(self.status().json()['status'], 'timed_out')
        self.assertIsNone(self.status().json()['actual_fit_evaluations'])
        with patch('backend.jobs.search_worker.subprocess.Popen') as start:
            consume(self.jobs, once=True)
            start.assert_not_called()
        self.fixture()
        self.submit()
        directory = self.jobs / self.body['request_id']
        run_job(directory, [str(self.root / 'no-executable')])
        self.assertEqual(self.status().json()['status'], 'failed')

    def test_interrupted_state_and_single_worker_lock(self):
        self.fixture()
        self.submit()
        directory = self.jobs / self.body['request_id']
        set_status(directory, 'running', 'test')
        with lock(self.jobs / '.worker.lock'):
            with self.assertRaises(Busy):
                consume(self.jobs, once=True)
        with patch('backend.jobs.search_worker.subprocess.Popen') as start:
            consume(self.jobs, once=True)
            start.assert_not_called()
        self.assertEqual(self.status().json()['status'], 'interrupted')

    def test_changed_snapshot_fails_without_report(self):
        self.fixture()
        self.submit()
        directory = self.jobs / self.body['request_id']
        (directory / 'source.csv').write_text('changed')
        consume(self.jobs, once=True)
        self.assertEqual(self.status().json()['status'], 'failed')
        self.assertFalse((directory / 'report.json').exists())

    def test_malformed_successful_worker_and_no_winner(self):
        self.fixture()
        self.submit()
        directory = self.jobs / self.body['request_id']
        run_job(directory, [sys.executable, '-c', 'pass'])
        self.assertEqual(self.status().json()['status'], 'failed')
        self.fixture()
        self.submit()
        directory = self.jobs / self.body['request_id']
        report = dict(actual_fit_evaluations=2, actual_model_calls=0,
                      reserved_test_evaluation='not_performed', result={'best_pipeline': None})
        (directory / 'report.json').write_text(json.dumps(report))
        run_job(directory, [sys.executable, '-c', 'pass'])
        self.assertEqual(self.status().json()['status'], 'failed')
        self.assertEqual(self.status().json()['actual_fit_evaluations'], 2)

    def test_parent_pipe_eof_stops_child(self):
        child = subprocess.Popen([sys.executable, '-c',
            'from backend.jobs.search_worker import parent_watchdog; parent_watchdog()'],
            cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            start_new_session=os.name != 'nt')
        try:
            child.stdin.close()
            self.assertNotEqual(child.wait(timeout=15), 0)
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()
