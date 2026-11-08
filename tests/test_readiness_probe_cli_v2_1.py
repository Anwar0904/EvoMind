"""Offline CLI exit-status and evidence-preservation regression tests."""
import contextlib
import io
import json
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from backend.evaluation import model_snapshot_v2_1 as snapshot_module
from backend.evaluation import readiness_probe_v2_1 as probe_module


class ReadinessProbeCLITests(unittest.TestCase):
    def invoke(self, outcome, expected_exit):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            snapshot = root / 'snapshot.json'
            snapshot.write_text('{}', encoding='utf-8')
            evidence = root / 'preserved-evidence.json'
            evidence.write_text('{"previous": "failed"}\n', encoding='utf-8')
            before = {p: p.read_bytes() for p in (snapshot, evidence)}
            plan = {'mode': 'proposal'}
            output = io.StringIO()
            with patch.object(snapshot_module, 'ROOT', root), \
                 patch.object(Path, 'cwd', return_value=root), \
                 patch.object(probe_module, 'prepare_probe', return_value=plan) as prepare, \
                 patch.object(probe_module, 'run_reserved', return_value=outcome) as run, \
                 patch.object(sys, 'argv', ['probe', '--snapshot', str(snapshot), '--mode', 'proposal']), \
                 contextlib.redirect_stdout(output):
                with self.assertRaises(SystemExit) as raised:
                    runpy.run_module('scripts.run_readiness_probe_v2_1', run_name='__main__')
            self.assertEqual(raised.exception.code, expected_exit)
            prepare.assert_called_once_with({}, mode='proposal')
            run.assert_called_once_with(
                root / 'artifacts/evaluations/readiness_probes_v2_1/initial_proposal_v1', plan)
            self.assertIn(json.dumps(outcome, indent=2), output.getvalue())
            self.assertEqual(before, {p: p.read_bytes() for p in before})
            self.assertEqual(set(root.iterdir()), set(before))

    def test_completed_exits_zero(self):
        self.invoke({'status': 'completed'}, 0)

    def test_failed_exits_nonzero_without_retry(self):
        self.invoke({'status': 'failed'}, 1)

    def test_inconclusive_exits_nonzero_without_retry(self):
        self.invoke({'status': 'inconclusive'}, 1)

    def test_unknown_or_missing_status_fails_closed(self):
        for outcome in ({'status': 'unexpected'}, {}):
            with self.subTest(outcome=outcome):
                self.invoke(outcome, 1)


if __name__ == '__main__':
    unittest.main()
