"""Results are a read-only projection, including real reports from both engines."""
import json
import os
from unittest.mock import patch

import unittest
import test_csv_search_api as helpers
from backend.jobs.csv_search import read_json, write_json
from backend.jobs.search_worker import consume


@unittest.skipIf(os.name == 'nt', 'Local search worker requires POSIX process groups')
class CSVSearchResultsTests(unittest.TestCase):
    setUp = helpers.CSVSearchAPITests.setUp
    fixture = helpers.CSVSearchAPITests.fixture
    submit = helpers.CSVSearchAPITests.submit
    # Reuse fixture helpers, not the parent test cases.
    def result_url(self):
        return '/api/v1/searches/' + self.body['request_id'] + '/results'

    def test_results_real_reports_and_corruption(self):
        for task in ('classification', 'regression'):
            for strategy in ('random', 'mutation_only'):
                with self.subTest(task=task, strategy=strategy):
                    self.fixture(task)
                    self.body['strategy'] = strategy
                    self.body['max_evaluations'] = 4 if strategy == 'mutation_only' else 2
                    self.assertEqual(self.submit().status_code, 202)
                    self.assertEqual(self.client.get(self.result_url()).status_code, 409)
                    consume(self.jobs, once=True)
                    directory = self.jobs / self.body['request_id']
                    self.assertEqual(read_json(directory / 'status.json')['status'], 'completed')
                    original = (directory / 'report.json').read_bytes()
                    with patch('backend.jobs.search_worker.run_job', side_effect=AssertionError('No training')):
                        response = self.client.get(self.result_url())
                    self.assertEqual(response.status_code, 200, response.text)
                    data = response.json()
                    self.assertEqual(data['score_scope'], 'validation')
                    self.assertEqual(len(data['candidates']), self.body['max_evaluations'])
                    scores = [r['metrics'][data['metric']] for r in data['candidates'] if r['eligible']]
                    self.assertEqual(scores, sorted(scores, reverse=task == 'classification'))
                    self.assertTrue(data['best']['selected'])
                    self.assertEqual(response.headers['cache-control'], 'no-store')
                    self.assertNotIn('source.csv', response.text)
                    self.assertNotIn('train_indices', response.text)
                    self.assertEqual(original, (directory / 'report.json').read_bytes())
                    for field, bad in [('actual_fit_evaluations', 99), ('selection_metric', 'invalid'), ('reserved_test_evaluation', 'performed')]:
                        report = json.loads(original)
                        report[field] = bad
                        write_json(directory / 'report.json', report)
                        self.assertEqual(self.client.get(self.result_url()).status_code, 503)
                    (directory / 'report.json').unlink()
                    self.assertEqual(self.client.get(self.result_url()).status_code, 503)
                    (directory / 'report.json').write_bytes(original)
                    target = directory / 'report-copy.json'
                    target.write_bytes(original)
                    (directory / 'report.json').unlink()
                    (directory / 'report.json').symlink_to(target)
                    self.assertEqual(self.client.get(self.result_url()).status_code, 503)

    def test_results_unknown_job(self):
        self.fixture()
        self.assertEqual(self.client.get(self.result_url()).status_code, 404)
