"""Local regression lifecycle orchestration; existing evaluators own test claims."""
import hashlib
import json
import math
from pathlib import Path

from backend.evaluation.csv_final import _write_final_receipt as atomic_json
from backend.evaluation.regression_final import _hash, _validate, evaluate_regression_final
from backend.evolution.environment import current_search_environment
from backend.evolution.regression_checkpoint import checkpoint_session, implementation
from backend.models.regression import _verify_receipt, export_regression, inspect_regression

ROOT = Path(__file__).resolve().parents[2]
RECEIPTS = ROOT / 'artifacts/evaluations/csv_regression_final'


def read_json(path):
    with Path(path).open('rb') as stream:
        raw = stream.read(32 * 1024 * 1024 + 1)
    if len(raw) > 32 * 1024 * 1024:
        raise ValueError('JSON artifact exceeds 32 MiB.')
    value = json.loads(raw)
    _hash(value)  # Reject nonfinite JSON.
    return value


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def identity():
    hashes = implementation()
    for name in ('backend/workflows/csv_regression.py', 'backend/evaluation/regression_final.py',
                 'backend/models/regression.py', 'scripts/demo_csv_regression.py'):
        hashes[name] = file_hash(ROOT / name)
    return {'environment': current_search_environment(), 'implementation': hashes}


def save_state(path, state):
    atomic_json(path, {'sha256': _hash(state), 'state': state})


def load_state(path):
    try:
        envelope = read_json(path)
        state = envelope['state']
        if (envelope['sha256'] != _hash(state) or state['version'] != 1
                or state['mode'] != 'csv_regression_workflow'
                or state['stage'] not in ('search', 'final', 'export', 'completed')):
            raise ValueError('Invalid workflow state or checksum.')
        required = {'version', 'mode', 'stage', 'csv_path', 'source_sha256', 'search_args',
                    'identity', 'receipt_directory', 'final_timeout', 'export_timeout',
                    'search_sha256', 'receipt_sha256', 'model_sha256', 'imported_report'}
        if set(state) != required:
            raise ValueError('Workflow fields are missing or unknown.')
        for key in ('csv_path', 'receipt_directory'):
            if not isinstance(state[key], str) or not Path(state[key]).is_absolute():
                raise ValueError('Workflow paths must be absolute.')
        if state['search_args'] is not None and (not isinstance(state['search_args'], list)
                or not all(isinstance(v, str) for v in state['search_args'])):
            raise ValueError('Invalid saved search settings.')
        for key in ('final_timeout', 'export_timeout'):
            if type(state[key]) not in (int, float) or not math.isfinite(state[key]) or state[key] <= 0:
                raise ValueError('Invalid saved timeout.')
        for key in ('source_sha256', 'search_sha256', 'receipt_sha256', 'model_sha256'):
            value = state[key]
            if value is not None and (not isinstance(value, str) or len(value) != 64
                    or any(c not in '0123456789abcdef' for c in value)):
                raise ValueError('Invalid saved artifact digest.')
        return state
    except (KeyError, TypeError) as exc:
        raise ValueError('Malformed workflow state.') from exc


def receipt_path(report, directory):
    p = report['data_provenance']
    key = _hash({'source_sha256': p['source_sha256'], 'target': p['target_column'],
                 'test_indices': sorted(p['partition']['reserved_test_indices'])})
    return Path(directory) / (key + '.json')


def run_workflow(directory, *, csv_path=None, search_args=None, search_report=None,
                 resume=False, pause_after=None, final_timeout=60, export_timeout=60):
    """Resume via saved controls; never repeat a completed search or final attempt.

    directory is a new local workspace, not a replacement receipt store. Resume
    requires unchanged CSV, code and runtime. A crash during export may repeat a
    development-only refit, but a published valid bundle is recovered as-is.
    """
    for value in (final_timeout, export_timeout):
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError('Stage timeouts must be positive and finite.')
    if pause_after is not None and (type(pause_after) is not int or pause_after < 1):
        raise ValueError('Pause count must be a positive integer.')
    if resume and (csv_path is not None or search_args is not None or search_report is not None):
        raise ValueError('Resume uses saved inputs and settings; do not supply new ones.')
    if not resume and (csv_path is None or (search_args is None) == (search_report is None)):
        raise ValueError('Supply a CSV and either search settings or a saved search report.')
    directory = Path(directory).resolve()
    state_path = directory / 'workflow.json'
    report_path = directory / 'search.json'
    model_path = directory / 'model.zip'
    with checkpoint_session(state_path, resume):
        if resume:
            state = load_state(state_path)
            if state['identity'] != identity():
                raise ValueError('Workflow code or runtime changed; use the original environment.')
        else:
            if any(p.name != 'workflow.json.lock' for p in directory.iterdir()):
                raise ValueError('Choose an empty workflow directory; existing files are preserved.')
            source = Path(csv_path).resolve()
            if source.stat().st_size > 10 * 1024 * 1024:
                raise ValueError('CSV exceeds 10 MiB.')
            imported = None if search_report is None else _validate(read_json(search_report))
            source_hash = file_hash(source)
            if search_args is not None:
                search_args = list(search_args)
                search_args[search_args.index('--csv') + 1] = str(source)
            if imported is not None and imported['data_provenance']['source_sha256'] != source_hash:
                raise ValueError('Saved search belongs to a different CSV.')
            if imported is not None and pause_after is not None:
                raise ValueError('Cannot pause an already completed imported search.')
            state = {'version': 1, 'mode': 'csv_regression_workflow', 'stage': 'search',
                     'csv_path': str(source), 'source_sha256': source_hash,
                     'search_args': search_args, 'identity': identity(),
                     'receipt_directory': str(RECEIPTS.resolve()),
                     'final_timeout': final_timeout, 'export_timeout': export_timeout,
                     'search_sha256': None, 'receipt_sha256': None, 'model_sha256': None,
                     'imported_report': imported}
            save_state(state_path, state)
        source = Path(state['csv_path'])
        if file_hash(source) != state['source_sha256']:
            raise ValueError('CSV changed since this workflow started; no worker started.')
        if state['stage'] == 'search':
            if state['imported_report'] is not None and not report_path.exists():
                atomic_json(report_path, state['imported_report'])
            report = read_json(report_path) if report_path.exists() else None
            if report is None or report.get('status') == 'paused':
                from scripts.demo_csv_regression import main as search
                checkpoint = directory / 'checkpoint.json'
                options = list(state['search_args']) + ['--checkpoint', str(checkpoint)]
                if checkpoint.exists():
                    options.append('--resume')
                if pause_after is not None:
                    options += ['--pause-after', str(pause_after)]
                report = search(options, report_path=report_path)
                if report is None or report['status'] == 'paused':
                    print('Workflow paused. Resume this directory to continue.')
                    return state
            report = _validate(report)
            if report['data_provenance']['source_sha256'] != state['source_sha256']:
                raise ValueError('Search source differs from workflow CSV.')
            state.update(stage='final', search_sha256=_hash(report), imported_report=None)
            save_state(state_path, state)
        report = _validate(read_json(report_path))
        if _hash(report) != state['search_sha256']:
            raise ValueError('Frozen search report changed; no worker started.')
        final_path = receipt_path(report, state['receipt_directory'])
        if state['stage'] == 'final':
            print('Final evaluation: using the frozen winner and reserved test partition.')
            if final_path.exists():
                receipt = read_json(final_path)
                if receipt.get('status') != 'completed':
                    raise ValueError('This holdout has an unfinished or failed final receipt. '
                                     'It cannot be retried; keep the receipt.')
                _verify_receipt(report, receipt)
                print('Reusing the matching completed final receipt; no test rescored.')
            else:
                receipt, _ = evaluate_regression_final(source, report,
                    output_dir=state['receipt_directory'], timeout_seconds=state['final_timeout'])
                _verify_receipt(report, receipt)
            state.update(stage='export', receipt_sha256=_hash(receipt))
            save_state(state_path, state)
        receipt = read_json(final_path)
        if _hash(receipt) != state['receipt_sha256']:
            raise ValueError('Final receipt changed; no worker started.')
        _verify_receipt(report, receipt)
        if state['stage'] == 'export':
            if not model_path.exists():
                print('Export: refitting on development rows only; test data is not rescored.')
                export_regression(source, report, receipt, output_path=model_path,
                                  timeout_seconds=state['export_timeout'])
            metadata, _ = inspect_regression(model_path)
            if (metadata['source_search_sha256'] != _hash(report)
                    or metadata['final_receipt_sha256'] != _hash(receipt)
                    or metadata['pipeline'] != report['result']['best_pipeline']):
                raise ValueError('Existing model does not belong to this workflow.')
            state.update(stage='completed', model_sha256=file_hash(model_path))
            save_state(state_path, state)
        if file_hash(model_path) != state['model_sha256']:
            raise ValueError('Exported model changed.')
        print('Workflow completed.')
        print('Selected:', report['result']['best_pipeline']['model']['name'])
        print('Validation metrics:', report['result']['ranked'][0]['metrics'])
        print('Reserved test metrics (final evaluation):', receipt['test_metrics'])
        print('Search report:', report_path)
        print('Final receipt:', final_path)
        print('Exported model:', model_path)
        print('Export is a development refit; its test metrics were not measured again.')
        return state
