"""Prediction API exercises real exported models without changing their receipts."""
import os
import unittest
from unittest.mock import patch

from backend.api.routes.predictions import router
from backend.jobs.csv_search import lock
import test_csv_model_export_api as exports


@unittest.skipIf(os.name == 'nt', 'Requires POSIX workers')
class PredictionTests(unittest.TestCase):
    fixture = exports.ModelExportTests.fixture
    submit_search = exports.ModelExportTests.submit_search
    ready = exports.ModelExportTests.ready
    finalized = exports.ModelExportTests.finalized
    url = exports.ModelExportTests.url

    def setUp(self):
        exports.ModelExportTests.setUp(self)
        self.client.app.include_router(router, prefix='/api/v1')

    def prediction_url(self):
        return self.url().replace('model-export', 'predictions')

    def post(self, content=b'x,category\n2,g0\n5,new-category\n'):
        return self.client.post(self.prediction_url(), content=content,
                               headers={'content-type': 'text/csv', 'x-evomind-predict-confirmed': 'true'})

    def test_real_prediction_both_tasks_and_invalid_inputs(self):
        for task in ('classification', 'regression'):
            with self.subTest(task=task):
                self.finalized(task)
                self.assertEqual(self.post().status_code, 409)
                exported = self.client.post(self.url(), json={'confirmed': True})
                self.assertEqual(exported.json()['status'], 'completed', exported.text)
                originals = {p: p.read_bytes() for root in (self.jobs, self.receipts)
                             for p in root.rglob('*') if p.is_file() and not p.name.startswith('.')}
                schema = self.client.get(self.url().replace('model-export', 'prediction-schema'))
                self.assertEqual(schema.status_code, 200, schema.text)
                self.assertEqual(schema.json()['feature_columns'], ['x', 'category'])
                self.assertEqual(schema.headers['cache-control'], 'no-store')
                with patch('backend.jobs.model_export.submit', side_effect=AssertionError('No refit')):
                    response = self.post()
                    self.assertEqual(response.status_code, 200, response.text)
                    value = response.json()
                    self.assertEqual(value['row_count'], 2)
                    self.assertEqual(len(value['predictions']), 2)
                    self.assertEqual(value['model_id'], exported.json()['model_id'])
                    self.assertEqual(value['actual_fit_evaluations'], 0)
                    self.assertEqual(value['actual_model_calls'], 0)
                    self.assertFalse(value['test_rescored'])
                    self.assertNotIn(str(self.root), response.text)
                    if task == 'classification':
                        self.assertEqual(len(value['probabilities']), 2)
                        for row in value['probabilities']:
                            self.assertAlmostEqual(sum(row), 1)
                for p, before in originals.items():
                    self.assertEqual(p.read_bytes(), before, str(p))
                for raw in [b'x,category,y\n1,g0,low\n', b'x,x\n1,2\n', b'x,category\n',
                            b'x,category\nwrong,g0\n', b'x,category\ninf,g0\n', b'\xff',
                            b'x,category\n1,g0,extra\n', b'x,category\n' + b'1,g0\n' * 10001]:
                    self.assertEqual(self.post(raw).status_code, 422)
                with lock(self.jobs / '.api-prediction.lock'):
                    self.assertEqual(self.post().status_code, 409)
                with patch('backend.jobs.csv_prediction.subprocess.Popen', side_effect=OSError('private path')):
                    failed = self.post()
                    self.assertEqual(failed.status_code, 503)
                    self.assertNotIn('private path', failed.text)
                with patch('backend.jobs.csv_prediction.WALL_TIMEOUT', 0.001):
                    self.assertEqual(self.post().status_code, 504)
                bundle = self.directory / 'model-export.zip'
                raw = bundle.read_bytes()
                bundle.write_bytes(b'corrupt')
                self.assertEqual(self.post().status_code, 503)
                bundle.write_bytes(raw)

    def test_request_guards_and_unknown_job(self):
        self.fixture()
        url = self.prediction_url()
        self.assertEqual(self.client.post(url, content=b'x\n1').status_code, 422)
        for confirmation in ('false', '1'):
            self.assertEqual(self.client.post(url, content=b'x\n1', headers={'x-evomind-predict-confirmed': confirmation}).status_code, 422)
        headers = {'x-evomind-predict-confirmed': 'true', 'content-type': 'text/csv'}
        self.assertEqual(self.client.post(url, content=b'', headers=headers).status_code, 422)
        self.assertEqual(self.client.post(url, content=b'x', headers={**headers, 'content-type': 'application/zip'}).status_code, 415)
        self.assertEqual(self.client.post(url, content=b'x', headers={**headers, 'content-encoding': 'gzip'}).status_code, 415)
        self.assertEqual(self.client.post(url, content=b'x', headers={**headers, 'content-length': '-1'}).status_code, 400)
        self.assertEqual(self.client.post(url, content=b'x', headers={**headers, 'content-length': str(10485761)}).status_code, 413)
        self.assertEqual(self.client.post(url, content=iter([b'x' * 10485760, b'x']), headers=headers).status_code, 413)
        self.assertEqual(self.post().status_code, 404)
        self.assertEqual(self.client.get('/api/v1/searches/not-a-uuid/prediction-schema').status_code, 422)
