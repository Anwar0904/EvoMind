"""Objectives affect decisions, persisted state, guidance and frozen winners."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from backend.ml.selection_metrics import resolve_metric
from backend.evolution.csv_search import run_csv_classification_search
from backend.evolution.regression_search import run_csv_regression_search
from backend.evaluation.csv_final import prepare_csv_final_inputs
from backend.evaluation.regression_final import _validate, evaluate_regression_final
from backend.evolution.llm_feedback import build_llm_feedback
from backend.evolution.compact_feedback import build_compact_llm_feedback
from backend.evolution.checkpoints import build_search_checkpoint
from backend.evolution.search import run_population_search
from backend.ml.fingerprints import fingerprint_classification_data
from backend.models.regression import export_regression, inspect_regression, predict_regression_csv
from backend.ai.regression_guidance import select_candidate
from backend.data.csv_preparation import prepare_classification_csv
from scripts.choose_csv_task import main as choose

ROOT = Path(__file__).resolve().parents[1]


class ObjectiveClient:
    def generate(self, prompt, **kwargs):
        if 'Maximize validation R2.' not in prompt:
            raise ValueError('Wrong objective')
        return '{"candidate_index": 0}'


class MetricSelectionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.csv = self.root / 'reg.csv'
        self.csv.write_text('x,cat,y\n' + ''.join(f'{i},g{i%3},{i*2+(i%7)*.4}\n' for i in range(60)))
        self.clf = self.root / 'clf.csv'
        self.clf.write_text('x,cat,y\n' + ''.join(f'{i},g{i%3},c{i%2}\n' for i in range(60)))
        self.reference = json.loads((ROOT / 'contracts/examples/pipeline.v1.json').read_text())
        self.reference['model']['hyperparameters']['max_iter'] = 5000

    def reg(self, **kwargs):
        options = dict(target_column='y', numeric_columns=['x'], max_evaluations=2)
        return run_csv_regression_search(self.csv, **(options | kwargs))

    def classification(self, **kwargs):
        options = dict(target_column='y', numeric_columns=['x'], max_evaluations=2)
        return run_csv_classification_search(self.clf, self.reference, **(options | kwargs))

    @staticmethod
    def regression_fit(spec, *args):
        first = spec['model']['name'] == 'ridge'
        return {'status': 'completed', 'metrics': {
            'rmse': 1. if first else 2., 'mae': .9 if first else .5,
            'r2': -.5 if first else -1.}, 'warning_categories': []}

    @staticmethod
    def classification_fit(spec, *args, **kwargs):
        first = spec['model']['name'] == 'logistic_regression'
        return {'status': 'completed', 'metrics': {
            'f1_macro': .9 if first else .6, 'accuracy': .7 if first else .95},
            'converged': True, 'warnings': []}

    def test_regression_objectives_and_legacy_reports(self):
        with patch('backend.evolution.regression_search._evaluate', side_effect=self.regression_fit):
            for strategy in ('random', 'mutation_only'):
                for metric, winner in [('rmse', 'ridge'), ('mae', 'random_forest_regressor'), ('r2', 'ridge')]:
                    with self.subTest(strategy=strategy, metric=metric):
                        report = self.reg(strategy=strategy, selection_metric=metric)
                        self.assertEqual(report['result']['best_pipeline']['model']['name'], winner)
                        self.assertEqual(_validate(report), report)
                        bad = deepcopy(report)
                        bad['selection_direction'] = 'wrong'
                        with self.assertRaises(ValueError):
                            _validate(bad)
                        bad = deepcopy(report)
                        bad['controls']['selection_metric'] = 'accuracy'
                        with self.assertRaises(ValueError):
                            _validate(bad)
            legacy = self.reg()
            del legacy['controls']['selection_metric']
            self.assertEqual(_validate(legacy), legacy)

    def test_classification_ranking_and_final_inputs_for_each_strategy(self):
        for strategy in ('random', 'mutation_only', 'llm_guided'):
            for metric, winner in [('f1_macro', 'logistic_regression'), ('accuracy', 'random_forest')]:
                with self.subTest(strategy=strategy, metric=metric), patch(
                    'backend.evolution.random_search.execution._evaluate', side_effect=self.classification_fit
                ), patch('backend.evolution.population.evaluate_with_diagnostics', side_effect=self.classification_fit):
                    opts = {} if strategy != 'llm_guided' else dict(
                        llm_client=ObjectiveClient(), llm_scheduling='after_measured_feedback')
                    report = self.classification(strategy=strategy, selection_metric=metric, **opts)
                    self.assertEqual(report['result']['best_pipeline']['model']['name'], winner)
                    frozen = prepare_csv_final_inputs(self.clf, report)
                    self.assertEqual(frozen.specification, report['result']['best_pipeline'])
                    bad = deepcopy(report)
                    bad['selection_metric'] = 'rmse'
                    with self.assertRaises(ValueError):
                        prepare_csv_final_inputs(self.clf, bad)
                    if metric == 'accuracy':
                        bad = deepcopy(report)
                        bad['result']['selection_metric'] = 'f1_macro'
                        with self.assertRaises(ValueError):
                            prepare_csv_final_inputs(self.clf, bad)

    def test_invalid_metrics_start_no_fits(self):
        with patch('backend.evolution.regression_search._evaluate') as regfit, patch(
                'backend.evolution.csv_search.prepare_classification_csv') as prepare:
            for metric in ('accuracy', 'f1_macro', 'unknown', [], True):
                with self.assertRaises(ValueError):
                    self.reg(selection_metric=metric)
            for metric in ('rmse', 'mae', 'r2', 'unknown', [], True):
                with self.assertRaises(ValueError):
                    self.classification(selection_metric=metric)
            regfit.assert_not_called()
            prepare.assert_not_called()

    def test_regression_resume_preserves_metric_and_rejects_changes(self):
        with patch('backend.evolution.regression_search._evaluate', side_effect=self.regression_fit) as fit:
            for metric in ('mae', 'r2'):
                cp = self.root / (metric+'.json')
                options = dict(selection_metric=metric, max_evaluations=12)
                expected = self.reg(**options)
                self.reg(**options, checkpoint_path=cp, pause_after_evaluations=8)
                before = cp.read_bytes()
                fit.reset_mock()
                with self.assertRaises(ValueError):
                    self.reg(max_evaluations=12, checkpoint_path=cp, resume=True)
                fit.assert_not_called()
                self.assertEqual(before, cp.read_bytes())
                resumed = self.reg(**options, checkpoint_path=cp, resume=True)
                self.assertEqual(resumed, expected)
                self.assertEqual(fit.call_count, 4)

    def test_feedback_uses_selected_metric(self):
        a = {'pipeline': self.reference, 'metrics': {'f1_macro': .9, 'accuracy': .5}, 'converged': True}
        b = deepcopy(a)
        b['pipeline']['model']['hyperparameters']['C'] = 10.
        b['metrics'] = {'f1_macro': .6, 'accuracy': .95}
        for build in (build_llm_feedback, build_compact_llm_feedback):
            result = build([a, b], [], selection_metric='accuracy')
            self.assertEqual(result['best_converged'][0]['accuracy'], .95)
            self.assertNotIn('f1_macro', result['best_converged'][0])
        response = select_candidate(ObjectiveClient(), [self.reference], [], 10, selection_metric='r2')
        self.assertEqual(response['status'], 'accepted')

    def test_regression_guidance_receives_metric(self):
        with patch('backend.evolution.regression_search._evaluate', side_effect=self.regression_fit), patch(
                'backend.ai.regression_guidance.select_candidate', return_value={
                    'status': 'accepted', 'model_calls': 1, 'candidate_index': 0}) as guide:
            report = self.reg(strategy='llm_guided', llm_client=ObjectiveClient(), max_evaluations=8,
                              selection_metric='mae')
            self.assertEqual(guide.call_args.kwargs['selection_metric'], 'mae')
            scores = [a['metrics']['mae'] for a in guide.call_args.args[2]]
            self.assertEqual(scores, sorted(scores))
            self.assertEqual(report['actual_model_calls'], 1)

    def test_population_rejects_nonfinite_selected_metric(self):
        from backend.evolution.population import evaluate_population
        import pandas as pd
        invalid = {'metrics': {'accuracy': float('nan'), 'f1_macro': .8},
                   'converged': True, 'warnings': []}
        with patch('backend.evolution.population.evaluate_with_diagnostics', return_value=invalid):
            result = evaluate_population([self.reference], pd.DataFrame({'x': [1, 2]}),
                pd.Series([0, 1]), numeric_columns=['x'], categorical_columns=[],
                validation_fraction=.2, random_seed=17, timeout_seconds=10,
                selection_metric='accuracy')
        self.assertEqual(result['ranked'], [])
        self.assertEqual(len(result['failures']), 1)

    def test_regression_metric_controls_mutation_parent(self):
        with patch('backend.evolution.regression_search._evaluate', side_effect=self.regression_fit):
            rmse = self.reg(max_evaluations=8)
            mae = self.reg(max_evaluations=8, selection_metric='mae')
        self.assertEqual(rmse['result']['history'][7]['operator'], 'mutation')
        self.assertEqual(mae['result']['history'][7]['operator'], 'mutation')
        self.assertEqual(rmse['result']['history'][7]['parent']['model']['name'], 'ridge')
        self.assertNotEqual(mae['result']['history'][7]['parent']['model']['name'], 'ridge')

    def test_wizard_defaults_change_cancel_and_task_reset(self):
        for answers, extra, expected in [
            (['y', ''], [], 'f1_macro'),
            (['y', 'metric', 'wrong', 'accuracy', ''], [], 'accuracy'),
            (['y', 'metric', 'cancel', ''], [], 'f1_macro'),
            (['y', ''], ['--metric', 'accuracy'], 'accuracy'),
            (['y', 'task', 'regression', ''], ['--metric', 'accuracy'], 'rmse'),
        ]:
            with patch('builtins.input', side_effect=answers), patch('scripts.demo_csv_search.main') as run:
                choose(['--csv', str(self.clf), *extra])
                argv = run.call_args.args[0]
                self.assertEqual(argv[argv.index('--metric')+1], expected)
        with patch('builtins.input', side_effect=['y']), patch('scripts.demo_csv_search.main') as run:
            choose(['--csv', str(self.clf), '--metric', 'mae'])
            run.assert_not_called()

    def test_classification_resume_locks_objective(self):
        from uuid import uuid4
        prepared = prepare_classification_csv(self.clf, target_column='y', numeric_columns=['x'])
        X, y = prepared.X_development, prepared.y_development
        options = dict(offspring_per_parent=2, survivor_count=2, max_generations=2,
                       numeric_columns=['x'], categorical_columns=['cat'],
                       validation_fraction=.2, random_seed=17, timeout_seconds=10)
        checkpoints = []
        class Pause(Exception):
            pass
        def pause(state):
            checkpoints.append(build_search_checkpoint(state, search_id=str(uuid4()),
                dataset_version_id='test', evaluation_protocol_id='test', configuration={
                    **options, 'data_fingerprints': {'development': fingerprint_classification_data(X, y)}}))
            raise Pause()
        with patch('backend.evolution.population.evaluate_with_diagnostics', side_effect=self.classification_fit):
            expected = run_population_search([self.reference], X, y, **options, selection_metric='accuracy')
            with self.assertRaises(Pause):
                run_population_search([self.reference], X, y, **options,
                                      selection_metric='accuracy', on_checkpoint=pause)
            resumed = run_population_search([self.reference], X, y, **options,
                                            selection_metric='accuracy', resume_checkpoint=checkpoints[0])
            self.assertEqual(resumed['history'], expected['history'])
            with self.assertRaises(ValueError):
                run_population_search([self.reference], X, y, **options, resume_checkpoint=checkpoints[0])

    def test_classification_guidance_objective_and_feedback(self):
        import test_feedback_guidance_integration as fixtures
        for format_name in ('legacy', 'compact'):
            owner = fixtures.FeedbackGuidanceIntegrationTests()
            owner.setUp()
            result = owner.search(selection_metric='accuracy', llm_feedback_format=format_name)
            self.assertEqual(result['selection_metric'], 'accuracy')
            self.assertEqual(len(owner.provider_calls), 1)
            prompt = owner.provider_calls[0]['prompt']
            self.assertIn('Maximize validation accuracy', prompt)
            self.assertIn('"accuracy":', prompt)
            self.assertNotIn('macro F1', prompt)

    def test_real_classification_accuracy_final_inputs(self):
        report = self.classification(strategy='random', selection_metric='accuracy')
        ranked = report['result']['ranked']
        self.assertEqual([r['metrics']['accuracy'] for r in ranked],
                         sorted([r['metrics']['accuracy'] for r in ranked], reverse=True))
        self.assertEqual(prepare_csv_final_inputs(self.clf, report).specification,
                         report['result']['best_pipeline'])

    def test_real_regression_mae_and_r2_export_predict(self):
        for metric in ('mae', 'r2'):
            with self.subTest(metric=metric):
                report = self.reg(selection_metric=metric, max_evaluations=1)
                receipt, _ = evaluate_regression_final(self.csv, report, output_dir=self.root / metric)
                self.assertEqual(receipt['status'], 'completed')
                self.assertEqual(receipt['selection_metric'], 'validation_'+metric)
                model = self.root / (metric+'.zip')
                metadata = export_regression(self.csv, report, receipt, output_path=model)
                self.assertEqual(metadata['selection_metric'], metric)
                self.assertEqual(inspect_regression(model)[0], metadata)
                new = self.root / 'new.csv'
                new.write_text('x,cat\n15,g1\n')
                self.assertEqual(predict_regression_csv(model, new, trusted=True)['row_count'], 1)
                bad = deepcopy(receipt)
                bad['selection_metric'] = 'validation_rmse'
                with patch('backend.models.regression._run') as worker:
                    with self.assertRaises(ValueError):
                        export_regression(self.csv, report, bad, output_path=self.root / 'bad.zip')
                    worker.assert_not_called()


if __name__ == '__main__':
    unittest.main()
