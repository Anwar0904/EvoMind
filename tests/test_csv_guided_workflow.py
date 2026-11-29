from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from backend.evaluation.regression_final import evaluate_regression_final
from backend.evolution.regression_search import run_csv_regression_search
from backend.models.regression import export_regression, predict_regression_csv
from backend.workflows import csv_regression as workflow
from scripts.run_csv_workflow import main


class GuidedWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.source = cls.root / 'source.csv'
        cls.source.write_text('x,category,y\n' + ''.join(
            f'{i},g{i%3},{2*i + (i%7)/10}\n' for i in range(60)))
        cls.report = run_csv_regression_search(cls.source, target_column='y', numeric_columns=['x'],
                                              max_evaluations=2, selection_metric='mae')
        cls.report_path = cls.root / 'report.json'
        cls.report_path.write_text(json.dumps(cls.report))
        cls.receipts = cls.root / 'receipts'
        cls.receipt, cls.receipt_path = evaluate_regression_final(
            cls.source, cls.report, output_dir=cls.receipts)
        cls.model = cls.root / 'original.zip'
        export_regression(cls.source, cls.report, cls.receipt, output_path=cls.model)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        self.work = tempfile.TemporaryDirectory(dir=self.root)
        self.directory = Path(self.work.name) / 'workflow'
        self.output = io.StringIO()
        self.quiet = redirect_stdout(self.output)
        self.quiet.__enter__()
        self.store = patch.object(workflow, 'RECEIPTS', self.receipts)
        self.store.start()

    def tearDown(self):
        self.store.stop()
        self.quiet.__exit__(None, None, None)
        self.work.cleanup()

    def import_run(self):
        return workflow.run_workflow(self.directory, csv_path=self.source, search_report=self.report_path)

    def copy_export(self, *a, output_path, **kw):
        shutil.copyfile(self.model, output_path)

    def test_existing_receipt_and_completed_workflow_are_reused_without_workers(self):
        before = self.receipt_path.read_bytes()
        with patch.object(workflow, 'evaluate_regression_final') as final, patch.object(
                workflow, 'export_regression', side_effect=self.copy_export) as export:
            state = self.import_run()
            self.assertEqual(state['stage'], 'completed')
            self.assertEqual(export.call_count, 1)
            again = workflow.run_workflow(self.directory, resume=True)
            self.assertEqual(again, state)
            self.assertEqual(export.call_count, 1)
            final.assert_not_called()
        self.assertEqual(before, self.receipt_path.read_bytes())
        self.assertEqual(json.loads((self.directory / 'search.json').read_text()), self.report)

    def test_real_pause_resume_final_export_and_prediction(self):
        store = Path(self.work.name) / 'new-receipts'
        with patch.object(workflow, 'RECEIPTS', store):
            state = workflow.run_workflow(self.directory, csv_path=self.source,
                search_args=['--csv', str(self.source), '--target', 'y', '--numeric-columns', 'x',
                             '--metric', 'mae', '--max-evaluations', '2'], pause_after=1)
        self.assertEqual(state['stage'], 'search')
        paused = workflow.read_json(self.directory / 'search.json')
        self.assertEqual(paused['actual_fit_evaluations'], 1)
        # Simulate a crash after checkpoint persistence but before report persistence.
        (self.directory / 'search.json').unlink()
        state = workflow.run_workflow(self.directory, resume=True)
        self.assertEqual(state['stage'], 'completed')
        finished = workflow.read_json(self.directory / 'search.json')
        self.assertEqual(finished['actual_fit_evaluations'], 2)
        self.assertEqual(finished['result']['attempts'][0], paused['result']['attempts'][0])
        self.assertEqual(finished['selection_metric'], 'mae')
        rows = Path(self.work.name) / 'new.csv'
        rows.write_text('x,category\n61,g1\n62,g2\n')
        prediction = predict_regression_csv(self.directory / 'model.zip', rows, trusted=True)
        self.assertEqual(prediction['row_count'], 2)
        with patch.object(workflow, 'evaluate_regression_final') as final, patch.object(
                workflow, 'export_regression') as export:
            workflow.run_workflow(self.directory, resume=True)
            final.assert_not_called()
            export.assert_not_called()

    def test_published_model_recovers_after_manifest_write_failure(self):
        original = workflow.save_state
        def fail_completed(path, state):
            if state['stage'] == 'completed':
                raise OSError('simulated interruption after model publication')
            original(path, state)
        with patch.object(workflow, 'save_state', side_effect=fail_completed), patch.object(
                workflow, 'export_regression', side_effect=self.copy_export):
            with self.assertRaises(OSError):
                self.import_run()
        self.assertEqual(workflow.load_state(self.directory / 'workflow.json')['stage'], 'export')
        with patch.object(workflow, 'export_regression') as export:
            self.assertEqual(workflow.run_workflow(self.directory, resume=True)['stage'], 'completed')
            export.assert_not_called()

    def test_completed_receipt_recovers_before_manifest_update(self):
        original = workflow.save_state
        def fail_export(path, state):
            if state['stage'] == 'export':
                raise OSError('simulated interruption after final')
            original(path, state)
        with patch.object(workflow, 'save_state', side_effect=fail_export):
            with self.assertRaises(OSError):
                self.import_run()
        with patch.object(workflow, 'evaluate_regression_final') as final, patch.object(
                workflow, 'export_regression', side_effect=self.copy_export):
            workflow.run_workflow(self.directory, resume=True)
            final.assert_not_called()

    def test_failed_started_and_unrelated_receipts_never_repeat_final(self):
        store = Path(self.work.name) / 'receipts'
        store.mkdir()
        path = workflow.receipt_path(self.report, store)
        with patch.object(workflow, 'RECEIPTS', store), patch.object(
                workflow, 'evaluate_regression_final') as final, patch.object(
                workflow, 'export_regression') as export:
            for status in ('started', 'failed', 'completed'):
                value = deepcopy(self.receipt)
                value['status'] = status
                if status == 'completed':
                    value['source_search_sha256'] = '0' * 64
                path.write_text(json.dumps(value))
                before = path.read_bytes()
                with self.assertRaises(ValueError):
                    workflow.run_workflow(Path(self.work.name) / status, csv_path=self.source,
                                          search_report=self.report_path)
                self.assertEqual(path.read_bytes(), before)
            final.assert_not_called()
            export.assert_not_called()

    def test_changed_source_report_receipt_and_model_stop_resume(self):
        with patch.object(workflow, 'export_regression', side_effect=self.copy_export):
            self.import_run()
        for path in (self.source, self.directory / 'search.json', self.receipt_path,
                     self.directory / 'model.zip'):
            raw = path.read_bytes()
            try:
                path.write_bytes(raw + b'\n' if path == self.source else b'{}')
                with patch.object(workflow, 'export_regression') as export:
                    with self.assertRaises((ValueError, KeyError)):
                        workflow.run_workflow(self.directory, resume=True)
                    export.assert_not_called()
            finally:
                path.write_bytes(raw)

    def test_export_failure_resumes_without_repeating_final(self):
        with patch.object(workflow, 'export_regression', side_effect=TimeoutError('export timeout')):
            with self.assertRaises(TimeoutError):
                self.import_run()
        self.assertFalse((self.directory / 'model.zip').exists())
        self.assertEqual(workflow.load_state(self.directory / 'workflow.json')['stage'], 'export')
        with patch.object(workflow, 'evaluate_regression_final') as final, patch.object(
                workflow, 'export_regression', side_effect=self.copy_export):
            workflow.run_workflow(self.directory, resume=True)
            final.assert_not_called()

    def test_checksum_and_environment_mismatch_block_resume(self):
        with patch.object(workflow, 'export_regression', side_effect=self.copy_export):
            self.import_run()
        path = self.directory / 'workflow.json'
        raw = path.read_bytes()
        value = workflow.read_json(path)
        value['state']['stage'] = 'final'
        path.write_text(json.dumps(value))
        with self.assertRaises(ValueError):
            workflow.run_workflow(self.directory, resume=True)
        path.write_bytes(raw)
        with patch.object(workflow, 'identity', return_value={}):
            with self.assertRaises(ValueError):
                workflow.run_workflow(self.directory, resume=True)

    def test_cli_reuses_setup_and_forwards_selected_metric(self):
        with patch('builtins.input', side_effect=['y', 'regression', 'metric', 'mae', '']), patch(
                'scripts.run_csv_workflow.run_workflow', return_value={'stage': 'search'}) as run:
            main(['--run-dir', str(self.directory), '--csv', str(self.source), '--pause-after', '4'])
        options = run.call_args.kwargs['search_args']
        self.assertEqual(options[options.index('--metric') + 1], 'mae')
        self.assertEqual(run.call_args.kwargs['pause_after'], 4)
        self.assertNotIn('--task', options)

    def test_cli_resume_does_not_prompt_or_allow_new_settings(self):
        with patch('builtins.input') as ask, patch('scripts.run_csv_workflow.run_workflow',
                return_value={'stage': 'search'}) as run:
            main(['--run-dir', str(self.directory), '--resume'])
            ask.assert_not_called()
            run.assert_called_once_with(self.directory, resume=True, pause_after=None)
            with self.assertRaises(SystemExit):
                main(['--run-dir', str(self.directory), '--resume', '--metric', 'r2'])

    def test_classification_and_cancel_start_no_workflow(self):
        with patch('scripts.run_csv_workflow.run_workflow') as run:
            with patch('builtins.input', side_effect=['y', 'classification', '']):
                with self.assertRaises(SystemExit):
                    main(['--run-dir', str(self.directory), '--csv', str(self.source)])
            with patch('builtins.input', return_value='cancel'):
                self.assertIsNone(main(['--run-dir', str(self.directory), '--csv', str(self.source)]))
            run.assert_not_called()

    def test_invalid_controls_existing_outputs_and_concurrent_lock(self):
        for value in (0, -1, float('nan'), True):
            with self.assertRaises(ValueError):
                workflow.run_workflow(self.directory, csv_path=self.source,
                    search_report=self.report_path, final_timeout=value)
        self.directory.mkdir()
        (self.directory / 'existing.txt').write_text('keep')
        with self.assertRaises(ValueError):
            self.import_run()
        self.assertEqual((self.directory / 'existing.txt').read_text(), 'keep')
        (self.directory / 'existing.txt').unlink()
        with workflow.checkpoint_session(self.directory / 'workflow.json', False):
            with self.assertRaises(ValueError):
                self.import_run()


if __name__ == '__main__':
    unittest.main()
