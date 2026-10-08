import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from backend.evaluation.study_ledger import StudyLedger
from scripts import run_seven_arm_pilot_v2 as r


def make_ledger(root, plans):
    StudyLedger.create(root, dict(schema_version='1.0', study_id='offline_fixture',
        configuration={'plans': copy.deepcopy(plans)},
        batches=[dict(key=p['plan_sha256'], fits=30, calls=p['maximum_calls']) for p in plans],
        total_fit_cap=30*len(plans), total_call_cap=sum(p['maximum_calls'] for p in plans)))


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)/'pilot'
        data = load_iris(as_frame=True)
        X, _, y, _ = train_test_split(data.data, data.target, test_size=.20,
            stratify=data.target, random_state=17)
        plans = {arm: {'plan_sha256': r.digest(arm), 'maximum_calls':
            int(arm.startswith(('pool_', 'proposal_'))), 'readiness': {}}
            for arm in r.prep.ARMS}
        self.protocol = dict(cases=[dict(case_id='iris-seed-17', dataset_name='iris',
            seed=17, development=r.prep.fingerprint_classification_data(X, y),
            execution_order=list(r.prep.ARMS), plans=plans)], execution_enabled=False,
            actual_fits=0, actual_calls=0, holdout_evaluations=0)
        self.protocol['protocol_sha256'] = r.digest(self.protocol)
        for module, name, kwargs in (
            (r.bound, 'load_readiness', {'return_value': {}}),
            (r.prep, 'build_protocol', {'side_effect': lambda _: copy.deepcopy(self.protocol)}),
            (r.pure, 'create_ledger', {'side_effect': make_ledger}),
            (r.bound, 'create_ledger', {'side_effect': make_ledger}),
        ):
            p = patch.object(module, name, **kwargs)
            p.start()
            self.addCleanup(p.stop)

    def execute(self, root, plan, X, y, status='completed'):
        ledger = StudyLedger(root)
        claim = ledger.reserve(plan['plan_sha256'])
        kwargs = {'actual_fits': 30, 'actual_calls': 0} if status == 'completed' else {}
        return ledger.record_outcome(claim, status=status, evidence={'fixture': True}, **kwargs)

    def test_initialize_is_exclusive_and_starts_no_execution(self):
        with patch.object(r.pure, 'execute_reserved') as pure, patch.object(r.bound, 'execute_reserved') as guided:
            r.initialize(self.root)
            self.assertEqual(r.history(self.root, r.load(self.root)), [])
            with self.assertRaises(FileExistsError):
                r.initialize(self.root)
            pure.assert_not_called()
            guided.assert_not_called()

    def test_order_and_failed_outcome_are_retained(self):
        r.initialize(self.root)
        with patch.object(r.pure, 'execute_reserved', side_effect=lambda *a: self.execute(*a, status='failed')):
            first = r.run_next(self.root)
        with patch.object(r.bound, 'execute_reserved', side_effect=self.execute):
            second = r.run_next(self.root)
        self.assertEqual(first['arm'], 'pure_random')
        self.assertEqual(first['outcome']['status'], 'failed')
        self.assertEqual(second['arm'], 'evolution')
        self.assertEqual(len(r.history(self.root, self.protocol)), 2)

    def test_crash_keeps_dispatch_and_lock_and_blocks_retry(self):
        r.initialize(self.root)
        with patch.object(r.pure, 'execute_reserved', side_effect=RuntimeError('fixture crash')):
            with self.assertRaises(RuntimeError):
                r.run_next(self.root)
        self.assertTrue((self.root/'runner.lock').exists())
        self.assertTrue((self.root/'000.dispatch.json').exists())
        with patch.object(r.pure, 'execute_reserved') as execute:
            with self.assertRaises(FileExistsError):
                r.run_next(self.root)
            execute.assert_not_called()
        with self.assertRaises(RuntimeError):
            r.history(self.root, self.protocol)

    def test_changed_protocol_blocks_execution(self):
        r.initialize(self.root)
        value = r.read(self.root/'protocol.json')
        value['cases'][0]['seed'] = 23
        (self.root/'protocol.json').write_text(r.json.dumps(value))
        with patch.object(r.pure, 'execute_reserved') as execute:
            with self.assertRaises(ValueError):
                r.run_next(self.root)
            execute.assert_not_called()

    def test_changed_receipt_blocks_next_dispatch(self):
        r.initialize(self.root)
        with patch.object(r.pure, 'execute_reserved', side_effect=self.execute):
            r.run_next(self.root)
        receipt = r.read(self.root/'000.receipt.json')
        receipt['outcome']['status'] = 'failed'
        (self.root/'000.receipt.json').write_text(r.json.dumps(receipt))
        with patch.object(r.bound, 'execute_reserved') as execute:
            with self.assertRaises(ValueError):
                r.run_next(self.root)
            execute.assert_not_called()

    def test_existing_lock_starts_no_dispatch(self):
        r.initialize(self.root)
        (self.root/'runner.lock').mkdir()
        with patch.object(r.pure, 'execute_reserved') as execute:
            with self.assertRaises(FileExistsError):
                r.run_next(self.root)
            execute.assert_not_called()
        self.assertFalse((self.root/'000.dispatch.json').exists())
