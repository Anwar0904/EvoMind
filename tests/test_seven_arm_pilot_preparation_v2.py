import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from backend.evolution.discovery_v2 import digest
from backend.ml.fingerprints import fingerprint_classification_data
from scripts import prepare_seven_arm_pilot_v2 as p

CODE = {'git_metadata_status': 'available', 'working_tree_dirty': False,
        'code_commit': 'offline_fixture'}


def fake_plan(X, y, **options):
    options = copy.deepcopy(options)
    variant = options.pop('variant', 'pure_random')
    options.pop('readiness', None)
    timeout = options.pop('timeout_seconds')
    inner = dict(variant=variant, dataset=fingerprint_classification_data(X, y),
                 controls=options, timeout_seconds=timeout)
    if variant == 'pure_random':
        inner['controls']['timeout_seconds'] = timeout
        value = inner
    else:
        value = {'search_plan': inner}
    value.update(code=copy.deepcopy(CODE), maximum_fits=30,
        maximum_calls=int(variant.startswith(('pool_', 'proposal_'))))
    value['plan_sha256'] = digest(value)
    return value


class PreparationTests(unittest.TestCase):
    def setUp(self):
        for target, name, kwargs in (
            (p.bound, '_clean_code', {'return_value': CODE}),
            (p.bound, 'build_plan', {'side_effect': fake_plan}),
            (p.pure, 'build_plan', {'side_effect': fake_plan}),
        ):
            patcher = patch.object(target, name, **kwargs)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_matrix_and_order_and_zero_execution(self):
        value = p.build_protocol({})
        self.assertEqual(len(value['cases']), 15)
        self.assertEqual(value['maximum_fits'], 3150)
        self.assertEqual(value['maximum_calls'], 60)
        for index, case in enumerate(value['cases']):
            offset = index % 7
            self.assertEqual(case['execution_order'], list(p.ARMS[offset:]+p.ARMS[:offset]))
            self.assertEqual(set(case['plans']), set(p.ARMS))
        self.assertFalse(value['execution_enabled'])
        self.assertEqual(value['holdout_evaluations'], 0)

    def test_deterministic_and_independent(self):
        a, b = p.build_protocol({}), p.build_protocol({})
        self.assertEqual(a, b)
        a['cases'][0]['plans'].clear()
        self.assertEqual(len(b['cases'][0]['plans']), 7)

    def test_changed_shared_data_is_rejected(self):
        def bad(*args, **kwargs):
            value = fake_plan(*args, **kwargs)
            value['search_plan']['dataset'] = {}
            value['plan_sha256'] = digest({k:v for k,v in value.items() if k != 'plan_sha256'})
            return value
        with patch.object(p.bound, 'build_plan', side_effect=bad):
            with self.assertRaises(ValueError):
                p.build_protocol({})

    def test_exclusive_save_and_readback(self):
        value = p.build_protocol({})
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)/'pilot'
            path = p.save_protocol(root, value)
            before = path.read_bytes()
            with self.assertRaises(FileExistsError):
                p.save_protocol(root, value)
            self.assertEqual(path.read_bytes(), before)

    def test_tampered_or_executed_protocol_is_not_saved(self):
        value = p.build_protocol({})
        with tempfile.TemporaryDirectory() as directory:
            for rehash in (False, True):
                bad = copy.deepcopy(value)
                bad['actual_calls'] = 1
                if rehash:
                    bad['protocol_sha256'] = digest({k:v for k,v in bad.items() if k != 'protocol_sha256'})
                with self.assertRaises(ValueError):
                    p.save_protocol(Path(directory)/'pilot', bad)
            self.assertFalse((Path(directory)/'pilot').exists())
