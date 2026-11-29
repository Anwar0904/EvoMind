"""Exercise the real upload routes with isolated storage; no database or fits."""
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from backend.api.routes.datasets import router, upload_root


class CSVUploadTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        app = FastAPI()
        app.include_router(router, prefix='/api/v1')
        app.dependency_overrides[upload_root] = lambda: self.root
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def upload(self, raw=b'x,code,target\n1,001,low\n2,002,high\n'):
        return self.client.post('/api/v1/datasets', content=raw, headers={'content-type': 'text/csv'})

    def setup(self, identifier, **body):
        return self.client.post(f'/api/v1/datasets/{identifier}/setup', json=body)

    def test_upload_roundtrip_setup_and_delete(self):
        raw = b'x,code,target\n1,001,low\n2,002,high\n'
        response = self.upload(raw)
        self.assertEqual(response.status_code, 201)
        data = response.json()
        self.assertEqual(data['sha256'], hashlib.sha256(raw).hexdigest())
        self.assertEqual(data['row_count'], 2)
        self.assertEqual((self.root / (data['dataset_id'] + '.csv')).read_bytes(), raw)
        advice = self.setup(data['dataset_id'], target='target').json()
        self.assertEqual(advice['task'], 'classification')
        self.assertEqual(advice['metric'], 'f1_macro')
        self.assertEqual(advice['numeric_columns'], ['x'])
        self.assertEqual(advice['categorical_columns'], ['code'])
        self.assertFalse(advice['training_started'])
        self.assertTrue(advice['requires_confirmation'])
        self.assertNotIn('low', str(advice))
        self.assertEqual(self.client.delete('/api/v1/datasets/' + data['dataset_id']).status_code, 204)
        self.assertEqual(self.setup(data['dataset_id'], target='target').status_code, 404)

    def test_ambiguous_numeric_requires_task_and_accepts_override(self):
        identifier = self.upload(b'x,y\n1,10\n2,20\n').json()['dataset_id']
        self.assertIsNone(self.setup(identifier, target='y').json()['task'])
        self.assertEqual(self.setup(identifier, target='y', metric='mae').status_code, 422)
        result = self.setup(identifier, target='y', task='regression', metric='mae', numeric_columns=[]).json()
        self.assertEqual(result['metric_direction'], 'minimize')
        self.assertEqual(result['categorical_columns'], ['x'])

    def test_invalid_csv_not_published(self):
        for raw in [b'', b'x,x\n1,2', b'x,y\n1', b'x,y\n1,2,3', b'x,y\n', b'x,y\n1,\xff', b'x,y\n1,\x00', b'x,y\n"unterminated,2']:
            with self.subTest(raw=raw):
                self.assertEqual(self.upload(raw).status_code, 422)
                self.assertEqual(list(self.root.iterdir()), [])

    def test_size_enforced_with_and_without_length(self):
        with patch('backend.api.routes.datasets.MAX_BYTES', 8):
            self.assertEqual(self.upload().status_code, 413)
            response = self.client.post('/api/v1/datasets', content=iter([b'x,y\n', b'1,2\n', b'3,4\n']), headers={'content-type': 'text/csv'})
            self.assertEqual(response.status_code, 413)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_media_type_encoding_and_bad_length(self):
        for headers, status in [({}, 415), ({'content-type': 'application/json'}, 415),
                                ({'content-type': 'text/csv', 'content-encoding': 'gzip'}, 415),
                                ({'content-type': 'text/csv', 'content-length': '-1'}, 400)]:
            self.assertEqual(self.client.post('/api/v1/datasets', content=b'x,y\n1,2', headers=headers).status_code, status)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_invalid_setup_and_unknown_ids(self):
        identifier = self.upload().json()['dataset_id']
        for body in [dict(target='absent'), dict(target='target', task='regression', metric='accuracy'),
                     dict(target='target', numeric_columns=['x', 'x']), dict(target='target', numeric_columns=['target']),
                     dict(target='target', numeric_columns=['missing']), dict(target='target', surprise=True)]:
            self.assertEqual(self.setup(identifier, **body).status_code, 422)
        self.assertEqual(self.setup('not-a-uuid', target='target').status_code, 422)
        self.assertEqual(self.setup('00000000-0000-0000-0000-000000000000', target='target').status_code, 404)
        self.assertEqual(len(list(self.root.iterdir())), 1)

    def test_blocked_target_and_nonfinite_feature(self):
        for raw in [b'x,y\n1,a\n2,a', b'x,y\n1,a\n2,', b'x,y\nnan,a\n2,b']:
            identifier = self.upload(raw).json()['dataset_id']
            self.assertEqual(self.setup(identifier, target='y').status_code, 422)

    def test_unique_ids_and_bom(self):
        raw = b'\xef\xbb\xbfx,y\n1,a\n2,b'
        first, second = self.upload(raw).json(), self.upload(raw).json()
        self.assertNotEqual(first['dataset_id'], second['dataset_id'])
        self.assertEqual(first['columns'], ['x', 'y'])
        self.assertEqual(len(list(self.root.iterdir())), 2)

    def test_symlink_is_not_read_or_deleted(self):
        identifier = '00000000-0000-0000-0000-000000000000'
        target = self.root / 'private'
        target.write_text('x,y\n1,2')
        link = self.root / (identifier + '.csv')
        try:
            link.symlink_to(target)
        except OSError:
            self.skipTest('Symlinks unavailable')
        self.assertEqual(self.setup(identifier, target='y').status_code, 404)
        self.assertEqual(self.client.delete('/api/v1/datasets/' + identifier).status_code, 404)
        self.assertTrue(target.exists())

    def test_failed_publication_cleans_temporary_file(self):
        with patch('backend.api.routes.datasets.os.link', side_effect=OSError('disk failure')):
            with self.assertRaises(OSError):
                self.upload()
        self.assertEqual(list(self.root.iterdir()), [])

    def test_row_and_column_limits(self):
        raw = (','.join('c' + str(i) for i in range(257)) + '\n' + ','.join(['1'] * 257)).encode()
        self.assertEqual(self.upload(raw).status_code, 422)
        self.assertEqual(self.upload(b'x,y\n' + b'1,2\n' * 100001).status_code, 422)
        self.assertEqual(list(self.root.iterdir()), [])
