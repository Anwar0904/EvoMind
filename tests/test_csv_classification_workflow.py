from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile, ZIP_STORED

import numpy as np

from backend.evaluation.csv_final import prepare_csv_final_inputs, run_csv_final_evaluation
from backend.evolution.csv_search import run_csv_classification_search
from backend.ml.builder import build_pipeline
from backend.ml.prediction import predict_classification_pipeline
from backend.models import csv_classification as models
from backend.workflows import csv_classification as workflow
from scripts.run_csv_classification_workflow import main

ROOT = Path(__file__).resolve().parents[1]


class ClassificationWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.csv = cls.root / 'source.csv'
        labels = ['猫', 'dog', 'bird']
        cls.csv.write_text('region,amount,target\n' + ''.join(
            f'region_{i%3},{i},{labels[i%3]}\n' for i in range(90)), encoding='utf-8')
        reference = json.loads((ROOT / 'contracts/examples/pipeline.v1.json').read_text())
        reference['model']['hyperparameters']['max_iter'] = 5000
        cls.report = run_csv_classification_search(cls.csv, reference, target_column='target',
            numeric_columns=['amount'], max_evaluations=2, strategy='random', selection_metric='accuracy')
        cls.search_path = cls.root / 'report.json'
        cls.search_path.write_text(json.dumps(cls.report), encoding='utf-8')
        cls.receipts = cls.root / 'receipts'
        cls.receipt = run_csv_final_evaluation(cls.csv, cls.report, receipt_directory=cls.receipts)
        cls.receipt_path = cls.receipts / (cls.receipt['source_search_sha256'] + '.json')
        cls.bundle = cls.root / 'original.zip'
        cls.metadata = models.export_classification(cls.csv, cls.report, cls.receipt, output_path=cls.bundle)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory(dir=self.root)
        self.addCleanup(self.tmpdir.cleanup)
        self.work = Path(self.tmpdir.name)
        self.directory = self.work / 'workflow'
        self.quiet = redirect_stdout(io.StringIO())
        self.quiet.__enter__()
        self.addCleanup(self.quiet.__exit__, None, None, None)
        self.store = patch.object(workflow, 'RECEIPTS', self.receipts)
        self.store.start()
        self.addCleanup(self.store.stop)

    def import_run(self, **kwargs):
        return workflow.run_workflow(self.directory, csv_path=self.csv, search_report=self.search_path, **kwargs)

    def copy_export(self, *args, output_path, **kwargs):
        shutil.copyfile(self.bundle, output_path)

    def test_roundtrip_unicode_labels_and_probability_order_match_development_refit(self):
        frozen = prepare_csv_final_inputs(self.csv, self.report)
        model = build_pipeline(frozen.specification, numeric_columns=frozen.numeric_columns,
                               categorical_columns=frozen.categorical_columns)
        model.fit(frozen.partition.X_development, frozen.partition.y_development)
        path = self.work / 'new.csv'
        path.write_text('amount,region\n92,region_1\n,unseen\n93,\n')
        X, _ = models.read_prediction_csv(path, self.metadata)
        expected = predict_classification_pipeline(model, X)
        actual = models.predict_classification_csv(self.bundle, path, trusted=True)
        self.assertEqual(actual['classes'], expected['classes'])
        self.assertIn('猫', actual['classes'])
        self.assertEqual(actual['predictions'], expected['predictions'])
        np.testing.assert_allclose(actual['probabilities'], expected['probabilities'], atol=1e-12)
        self.assertEqual(self.metadata['training_rows'], 72)
        self.assertFalse(self.metadata['test_rescored'])
        self.assertIsNone(self.metadata['refit_model_test_metrics'])

    def test_only_development_rows_reach_export_worker(self):
        frozen = prepare_csv_final_inputs(self.csv, self.report)
        def observe(target, args, timeout):
            X, y = args[1:3]
            self.assertEqual(list(X.index), list(frozen.partition.X_development.index))
            self.assertEqual(list(y.index), list(X.index))
            self.assertTrue(set(X.index).isdisjoint(frozen.partition.X_test.index))
            raise RuntimeError('inspection stop')
        with patch.object(models, '_run', side_effect=observe):
            with self.assertRaises(RuntimeError):
                models.export_classification(self.csv, self.report, self.receipt, output_path=self.work / 'model.zip')

    def test_invalid_receipts_and_legacy_provenance_start_no_export(self):
        with patch.object(models, '_run') as worker:
            for name, value in [('status', 'failed'), ('source_search_sha256', '0'*64),
                                ('selection_metric', 'f1_macro'), ('environment', {}),
                                ('implementation_sha256', {}), ('promotion_allowed', True)]:
                receipt = deepcopy(self.receipt)
                receipt[name] = value
                with self.assertRaises(ValueError):
                    models.export_classification(self.csv, self.report, receipt, output_path=self.work / 'bad.zip')
            receipt = deepcopy(self.receipt)
            receipt['report']['converged'] = False
            with self.assertRaises(ValueError):
                models.export_classification(self.csv, self.report, receipt, output_path=self.work / 'bad.zip')
            worker.assert_not_called()

    def test_changed_source_and_existing_output_start_no_export(self):
        changed = self.work / 'changed.csv'
        changed.write_bytes(self.csv.read_bytes() + b'new,91,dog\n')
        with patch.object(models, '_run') as worker:
            with self.assertRaises(ValueError):
                models.export_classification(changed, self.report, self.receipt, output_path=self.work / 'bad.zip')
            with self.assertRaises(FileExistsError):
                models.export_classification(self.csv, self.report, self.receipt, output_path=self.bundle)
            worker.assert_not_called()

    def test_prediction_input_and_trust_rejected_before_deserialization(self):
        with patch.object(models, '_run') as worker:
            with self.assertRaises(ValueError):
                models.predict_classification_csv(self.bundle, self.csv)
            for text in ['amount,target\n1,dog\n', 'amount,region,target\n1,g,dog\n',
                         'amount,amount\n1,2\n', 'amount,region\ninf,g\n',
                         'amount,region\ninvalid,g\n', 'amount,region\n1\n', 'amount,region\n']:
                path = self.work / 'bad.csv'
                path.write_text(text)
                with self.assertRaises(ValueError):
                    models.predict_classification_csv(self.bundle, path, trusted=True)
            worker.assert_not_called()

    def test_bundle_corruption_runtime_and_classes_rejected_without_load(self):
        with ZipFile(self.bundle) as z:
            metadata = json.loads(z.read('metadata.json'))
            blob = z.read('model.zip')
        for change in ('payload', 'runtime', 'labels'):
            m = deepcopy(metadata)
            payload = blob
            if change == 'payload':
                payload += b'bad'
            elif change == 'runtime':
                m['environment']['python'] = '0'
            else:
                m['classes'] = []
            path = self.work / 'corrupt.zip'
            with ZipFile(path, 'w', ZIP_STORED) as z:
                z.writestr('metadata.json', json.dumps(m))
                z.writestr('model.zip', payload)
            with patch('joblib.load') as load:
                with self.assertRaises(ValueError):
                    models.inspect_classification(path)
                load.assert_not_called()

    def test_prediction_validation_rejects_invalid_probability_rows(self):
        for probabilities in ([[float('nan'), 0]], [[.2, .2]], [[-1, 2]], [[1]], [[True, 0]]):
            with self.assertRaises(ValueError):
                models.validate_predictions({'classes':['a','b'], 'predictions':['a'],
                                             'probabilities':probabilities}, 1)

    def test_export_and_prediction_timeout_do_not_publish(self):
        path = self.work / 'timeout.zip'
        with self.assertRaises(TimeoutError):
            models.export_classification(self.csv, self.report, self.receipt,
                output_path=path, timeout_seconds=.000001)
        self.assertFalse(path.exists())
        rows = self.work / 'new.csv'
        rows.write_text('region,amount\ng,1\n')
        with self.assertRaises(TimeoutError):
            models.predict_classification_csv(self.bundle, rows, trusted=True, timeout_seconds=.000001)
        for timeout in (0, -1, True, float('nan')):
            with self.assertRaises(ValueError):
                models.export_classification(self.csv, self.report, self.receipt,
                    output_path=path, timeout_seconds=timeout)

    def test_existing_receipt_and_completed_workflow_reuse_without_workers(self):
        before = self.receipt_path.read_bytes()
        with patch.object(workflow, 'run_csv_final_evaluation') as final, patch.object(
                workflow, 'export_classification', side_effect=self.copy_export) as export:
            state = self.import_run()
            self.assertEqual(state['stage'], 'completed')
            self.assertEqual(workflow.run_workflow(self.directory, resume=True), state)
            final.assert_not_called()
            self.assertEqual(export.call_count, 1)
        self.assertEqual(before, self.receipt_path.read_bytes())

    def test_real_search_stop_resume_final_export_prediction(self):
        with patch.object(workflow, 'RECEIPTS', self.work / 'new-receipts'):
            state = workflow.run_workflow(self.directory, csv_path=self.csv,
                search_args=['--csv',str(self.csv),'--target','target','--numeric-columns','amount',
                             '--strategy','mutation_only','--metric','f1_macro','--max-evaluations','2'],
                stop_after_search=True)
        self.assertEqual(state['stage'], 'final')
        before = (self.directory / 'search.json').read_bytes()
        with patch('scripts.demo_csv_search.main') as search:
            state = workflow.run_workflow(self.directory, resume=True)
            search.assert_not_called()
        self.assertEqual(state['stage'], 'completed')
        self.assertEqual(before, (self.directory / 'search.json').read_bytes())
        rows = self.work / 'new.csv'
        rows.write_text('amount,region\n95,region_2\n')
        self.assertEqual(models.predict_classification_csv(self.directory/'model.zip', rows, trusted=True)['row_count'], 1)

    def test_interrupted_search_never_restarts_fits(self):
        with patch('scripts.demo_csv_search.main', side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                workflow.run_workflow(self.directory, csv_path=self.csv,
                                     search_args=['--csv',str(self.csv)])
        with patch('scripts.demo_csv_search.main') as search:
            with self.assertRaisesRegex(ValueError, 'interrupted'):
                workflow.run_workflow(self.directory, resume=True)
            search.assert_not_called()

    def test_completed_report_recovers_after_search_crash(self):
        def completed_then_crash(args, report_path):
            workflow.atomic_json(report_path, self.report)
            raise KeyboardInterrupt
        with patch('scripts.demo_csv_search.main', side_effect=completed_then_crash):
            with self.assertRaises(KeyboardInterrupt):
                workflow.run_workflow(self.directory, csv_path=self.csv, search_args=['--csv',str(self.csv)])
        with patch('scripts.demo_csv_search.main') as search, patch.object(
                workflow,'export_classification',side_effect=self.copy_export):
            workflow.run_workflow(self.directory, resume=True)
            search.assert_not_called()

    def test_final_and_model_publication_recover_after_manifest_failure(self):
        original = workflow.save_state
        for stage in ('export', 'completed'):
            directory = self.work / stage
            def fail(path, state):
                if state['stage'] == stage:
                    raise OSError('simulated manifest failure')
                original(path, state)
            with patch.object(workflow, 'save_state', side_effect=fail), patch.object(
                    workflow, 'export_classification', side_effect=self.copy_export):
                with self.assertRaises(OSError):
                    workflow.run_workflow(directory, csv_path=self.csv, search_report=self.search_path)
            with patch.object(workflow, 'run_csv_final_evaluation') as final, patch.object(
                    workflow, 'export_classification', side_effect=self.copy_export) as export:
                workflow.run_workflow(directory, resume=True)
                final.assert_not_called()
                self.assertEqual(export.call_count, 0 if stage == 'completed' else 1)

    def test_failed_or_started_receipt_is_preserved(self):
        for status in ('started','failed'):
            store = self.work / status
            store.mkdir()
            path = store / self.receipt_path.name
            value = deepcopy(self.receipt)
            value['status'] = status
            path.write_text(json.dumps(value))
            before = path.read_bytes()
            with patch.object(workflow,'RECEIPTS',store), patch.object(workflow,'run_csv_final_evaluation') as final:
                with self.assertRaises(ValueError):
                    workflow.run_workflow(self.work / (status+'-workflow'), csv_path=self.csv, search_report=self.search_path)
                final.assert_not_called()
            self.assertEqual(before,path.read_bytes())

    def test_workflow_corruption_and_changed_artifacts_block_resume(self):
        with patch.object(workflow,'export_classification',side_effect=self.copy_export):
            self.import_run()
        for path in (self.csv,self.directory/'workflow.json',self.directory/'search.json',
                     self.receipt_path,self.directory/'model.zip'):
            before = path.read_bytes()
            try:
                path.write_bytes(b'{}')
                with patch.object(workflow,'export_classification') as export:
                    with self.assertRaises(ValueError):
                        workflow.run_workflow(self.directory,resume=True)
                    export.assert_not_called()
            finally:
                path.write_bytes(before)
        with patch.object(workflow,'identity',return_value={}):
            with self.assertRaises(ValueError):
                workflow.run_workflow(self.directory,resume=True)

    def test_cli_setup_metric_provider_forwarding_and_resume(self):
        with patch('builtins.input',side_effect=['target','metric','accuracy','']), patch(
                'scripts.run_csv_classification_workflow.run_workflow',return_value={'stage':'final'}) as run:
            main(['--run-dir',str(self.directory),'--csv',str(self.csv), '--strategy','llm_guided',
                  '--provider','ollama','--model','qwen2.5:3b'])
            opts=run.call_args.kwargs['search_args']
            self.assertEqual(opts[opts.index('--metric')+1],'accuracy')
            self.assertIn('after_measured_feedback',opts)
        with patch('builtins.input') as ask, patch('scripts.run_csv_classification_workflow.run_workflow',
                return_value={'stage':'completed'}):
            main(['--run-dir',str(self.directory),'--resume'])
            ask.assert_not_called()

    def test_cli_cancellation_and_regression_rejection_start_no_work(self):
        with patch('scripts.run_csv_classification_workflow.run_workflow') as run:
            with patch('builtins.input',return_value='cancel'):
                self.assertIsNone(main(['--run-dir',str(self.directory),'--csv',str(self.csv)]))
            with patch('builtins.input',side_effect=['target','']):
                with self.assertRaises(SystemExit):
                    main(['--run-dir',str(self.directory),'--csv',str(self.csv),'--task','regression'])
            run.assert_not_called()

    def test_existing_directory_invalid_controls_and_concurrent_lock(self):
        for value in (True,0,-1,float('nan')):
            with self.assertRaises(ValueError):
                self.import_run(final_timeout=value)
        self.directory.mkdir()
        (self.directory/'keep.txt').write_text('keep')
        with self.assertRaises(ValueError):
            self.import_run()
        (self.directory/'keep.txt').unlink()
        with workflow.checkpoint_session(self.directory/'workflow.json',False):
            with self.assertRaises(ValueError):
                self.import_run()


if __name__ == '__main__':
    unittest.main()
