"""Offline regressions for internally inconsistent readiness-pass evidence."""
import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import test_readiness_probe_v2_1 as fixture
from backend.evaluation import readiness_probe_v2_1 as p
from backend.evolution.discovery_v2_1 import digest


class ReadinessReceiptEvidenceTests(unittest.TestCase):
    def setUp(self):
        fixture.ProbeTests.setUp(self)

    def receipt(self, mode):
        return fixture.ProbeTests.perform(self, mode=mode)

    def changed(self, receipt, updates):
        value = copy.deepcopy(receipt)
        value['decision'].update(updates)
        value['receipt_sha256'] = digest({
            k: v for k, v in value.items() if k != 'receipt_sha256'
        })
        return value

    def test_valid_passes_remain_accepted(self):
        for mode in ('pool', 'proposal'):
            with self.subTest(mode=mode):
                plan, raw, receipt = self.receipt(mode)
                self.assertEqual(p._validate_receipt(receipt, plan), 1)
                raw.generate.assert_called_once()

    def test_rehashed_inconsistent_pass_decisions_are_rejected(self):
        changes = [
            {'response_sha256': None},
            {'response_sha256': 'x' * 64},
            {'response_sha256': 'a' * 63},
            {'response_bytes': None},
            {'response_bytes': False},
            {'response_bytes': 0},
            {'response_bytes': 8193},
            {'reason': 'repeated_configuration'},
            {'max_request_bytes': 1},
            {'max_request_bytes': True},
            {'error_type': 'ValueError'},
            {'rejected_candidate_id': 'a' * 64},
        ]
        for mode in ('pool', 'proposal'):
            plan, _, receipt = self.receipt(mode)
            for change in changes:
                with self.subTest(mode=mode, change=change):
                    with self.assertRaises(ValueError):
                        p._validate_receipt(self.changed(receipt, change), plan)

    def test_invalid_pass_retains_reservation_and_blocks_repeat(self):
        plan, _, receipt = self.receipt('pool')
        changed = self.changed(receipt, {'response_sha256': None})
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / 'probe'
            with patch.object(p, '_execute', return_value=changed) as execute:
                outcome = p.run_reserved(root, plan)
                self.assertEqual(outcome['status'], 'failed')
                self.assertEqual(outcome['reserved_calls'], 1)
                self.assertIsNone(outcome['actual_calls'])
                with self.assertRaises(FileExistsError):
                    p.run_reserved(root, plan)
                execute.assert_called_once()


if __name__ == '__main__':
    unittest.main()
