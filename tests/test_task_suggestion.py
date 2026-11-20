import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from backend.data.task_suggestion import read_csv_preview, suggest_task, infer_feature_types
from scripts.choose_csv_task import main


class TaskSuggestionTests(unittest.TestCase):
    def test_text_and_decimal_advice(self):
        self.assertEqual(suggest_task(['yes', 'no'] * 30)['suggested_task'], 'classification')
        self.assertEqual(suggest_task([str(i + .25) for i in range(40)])['suggested_task'], 'regression')

    def test_numeric_ambiguity_and_bad_targets(self):
        for values in (['0', '1'] * 30, list(range(50)), ['1.5', '2.5'] * 30):
            self.assertIsNone(suggest_task(values)['suggested_task'])
        for values in ([], ['a', ''], ['1', 'inf'], ['1', '1.0'], ['a'] * 4):
            self.assertTrue(suggest_task(values)['blocked'])

    def run_wizard(self, content, answers, extra=None):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'data.csv'
            p.write_text(content)
            with patch('builtins.input', side_effect=answers), patch('scripts.demo_csv_search.main') as run:
                main(['--csv', str(p), *(extra or [])])
                return run

    def test_clear_classification_needs_only_target_and_start(self):
        run = self.run_wizard('x,y\n1,a\n2,b\n', ['2', ''])
        args = run.call_args.args[0]
        self.assertEqual(args[1], 'classification')
        self.assertEqual(args[args.index('--numeric-columns') + 1:], ['x'])

    def test_ambiguous_target_asks_task_and_accepts_lowercase_run(self):
        run = self.run_wizard('x,y\n1,0\n2,1\n', ['y', 'Classification', 'run'])
        self.assertEqual(run.call_args.args[0][1], 'classification')

    def test_clear_regression_and_task_override(self):
        content = 'x,y\n' + ''.join(f'{i},{i + .25}\n' for i in range(40))
        run = self.run_wizard(content, ['y', ''])
        self.assertEqual(run.call_args.args[0][1], 'regression')
        run = self.run_wizard(content, ['y', 'task', 'classification', ''])
        self.assertEqual(run.call_args.args[0][1], 'classification')

    def test_cancellation_and_invalid_input_retry(self):
        content = 'x,y\n1,a\n2,b\n'
        self.run_wizard(content, ['2', 'cancel']).assert_not_called()
        self.run_wizard(content, ['cancel']).assert_not_called()
        self.run_wizard('x,y\n1,a\n2,a\n', ['2']).assert_not_called()
        run = self.run_wizard(content, ['wrong', '2', ''])
        self.assertEqual(run.call_count, 1)
        self.run_wizard('x,y\n1,0\n2,1\n', ['y', 'invalid', 'cancel']).assert_not_called()

    def test_feature_typing_and_override(self):
        names = ['value', 'code', 'customer_id', 'town', 'y']
        rows = [['1.5', '001', '12', 'A', '0'], ['', '002', '13', 'B', '1']]
        result = infer_feature_types(names, rows, 'y')
        self.assertEqual(result['numeric_columns'], ['value'])
        self.assertEqual(result['categorical_columns'], names[1:4])
        with self.assertRaises(ValueError):
            infer_feature_types(['x', 'y'], [['inf', '0']], 'y')
        run = self.run_wizard('x,y\n1,a\n2,b\n', ['y', ''], ['--numeric-columns'])
        self.assertEqual(run.call_args.args[0][-1], '--numeric-columns')
        self.run_wizard('x,y\n1,a\n2,b\n', ['y'], ['--numeric-columns', 'y']).assert_not_called()

    def test_malformed_csv(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'data.csv'
            for content in ('x,x\n1,2\n', 'x,y\n1,2,3\n'):
                p.write_text(content)
                with self.assertRaises(ValueError):
                    read_csv_preview(p)
