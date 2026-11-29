"""Guided classification lifecycle with durable stage recovery."""
import math
from pathlib import Path

from backend.evaluation.csv_final import prepare_csv_final_inputs, run_csv_final_evaluation
from backend.evolution.environment import current_search_environment
from backend.evolution.regression_checkpoint import checkpoint_session
from backend.models.csv_classification import digest, verify_receipt, export_classification, inspect_classification
from backend.workflows.csv_regression import atomic_json, read_json, file_hash

ROOT = Path(__file__).resolve().parents[2]
RECEIPTS = ROOT / 'artifacts/evaluations/csv_final'


def identity():
    # Include search and model dependencies without binding to git commit/dirty status.
    files = []
    for folder in ('backend/ai', 'backend/data', 'backend/evolution', 'backend/evaluation',
                   'backend/ml', 'backend/models', 'backend/workflows'):
        files.extend((ROOT / folder).rglob('*.py'))
    files.extend((ROOT / 'contracts').rglob('*.json'))
    files.extend(ROOT / p for p in ('scripts/demo_csv_search.py', 'scripts/choose_csv_task.py',
                                   'scripts/run_csv_classification_workflow.py'))
    return {'environment': current_search_environment(),
            'implementation': {str(p.relative_to(ROOT)): file_hash(p) for p in sorted(files)}}


def save_state(path, state):
    atomic_json(path, {'sha256': digest(state), 'state': state})


def load_state(path):
    try:
        envelope = read_json(path)
        state = envelope['state']
        if (envelope['sha256'] != digest(state) or state['version'] != 1
                or state['mode'] != 'csv_classification_workflow'
                or state['stage'] not in ('ready', 'search_started', 'final', 'export', 'completed')):
            raise ValueError('Invalid workflow state/checksum.')
        required = {'version', 'mode', 'stage', 'csv_path', 'source_sha256', 'search_args',
                    'identity', 'receipt_directory', 'final_timeout', 'export_timeout',
                    'search_sha256', 'receipt_sha256', 'model_sha256', 'imported_report'}
        if set(state) != required:
            raise ValueError('Workflow fields are missing or unknown.')
        for key in ('csv_path', 'receipt_directory'):
            if not isinstance(state[key], str) or not Path(state[key]).is_absolute():
                raise ValueError('Invalid saved path.')
        for key in ('final_timeout', 'export_timeout'):
            _timeout(state[key])
        if state['search_args'] is not None and (not isinstance(state['search_args'], list)
                or not all(isinstance(x, str) for x in state['search_args'])):
            raise ValueError('Invalid saved search settings.')
        return state
    except (KeyError, TypeError) as exc:
        raise ValueError('Malformed classification workflow state.') from exc


def _timeout(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError('Timeout must be positive and finite.')


def run_workflow(directory, *, csv_path=None, search_args=None, search_report=None,
                 resume=False, stop_after_search=False, final_timeout=60, export_timeout=60):
    _timeout(final_timeout)
    _timeout(export_timeout)
    if type(stop_after_search) is not bool:
        raise ValueError('Stop-after-search must be boolean.')
    if resume and any(v is not None for v in (csv_path, search_args, search_report)):
        raise ValueError('Resume uses saved settings; do not supply new inputs.')
    if not resume and (csv_path is None or (search_args is None) == (search_report is None)):
        raise ValueError('Supply a CSV and either search settings or a saved report.')
    directory = Path(directory).resolve()
    state_path, report_path, model_path = (directory / p for p in ('workflow.json', 'search.json', 'model.zip'))
    with checkpoint_session(state_path, resume):
        if resume:
            state = load_state(state_path)
            if state['identity'] != identity():
                raise ValueError('Workflow code/runtime changed; use the original environment.')
        else:
            if any(p.name != 'workflow.json.lock' for p in directory.iterdir()):
                raise ValueError('Choose an empty workflow directory.')
            source = Path(csv_path).resolve()
            if source.stat().st_size > 10 * 1024 * 1024:
                raise ValueError('CSV exceeds 10 MiB.')
            imported = None if search_report is None else read_json(search_report)
            if imported is not None:
                prepare_csv_final_inputs(source, imported)
            if search_args is not None:
                search_args = list(search_args)
                search_args[search_args.index('--csv') + 1] = str(source)
            state = {'version': 1, 'mode': 'csv_classification_workflow', 'stage': 'ready',
                     'csv_path': str(source), 'source_sha256': file_hash(source), 'search_args': search_args,
                     'identity': identity(), 'receipt_directory': str(RECEIPTS.resolve()),
                     'final_timeout': final_timeout, 'export_timeout': export_timeout,
                     'search_sha256': None, 'receipt_sha256': None, 'model_sha256': None,
                     'imported_report': imported}
            save_state(state_path, state)
        source = Path(state['csv_path'])
        if file_hash(source) != state['source_sha256']:
            raise ValueError('CSV changed; no worker started.')
        if state['stage'] in ('ready', 'search_started'):
            if state['imported_report'] is not None and not report_path.exists():
                atomic_json(report_path, state['imported_report'])
            if not report_path.exists():
                if state['stage'] == 'search_started':
                    raise ValueError('Classification search was interrupted before saving its report. '
                                     'This command cannot resume individual fits and will not silently restart them.')
                state['stage'] = 'search_started'
                save_state(state_path, state)  # Persist before any fits/provider calls.
                from scripts.demo_csv_search import main as search
                search(state['search_args'], report_path=report_path)
            report = read_json(report_path)
            frozen = prepare_csv_final_inputs(source, report)
            state.update(stage='final', search_sha256=frozen.source_search_sha256, imported_report=None)
            save_state(state_path, state)
        report = read_json(report_path)
        if digest(report) != state['search_sha256']:
            raise ValueError('Frozen search report changed.')
        frozen = prepare_csv_final_inputs(source, report)
        final_path = Path(state['receipt_directory']) / (frozen.source_search_sha256 + '.json')
        if state['stage'] == 'final':
            if stop_after_search:
                print('Search completed. Stopped before final evaluation; use --resume to continue.')
                return state
            if final_path.exists():
                receipt = read_json(final_path)
                verify_receipt(frozen, report, receipt)
                print('Reusing matching completed final receipt; no test rescored.')
            else:
                print('Final evaluation: one reserved-test attempt for this frozen search report.')
                receipt = run_csv_final_evaluation(source, report,
                    receipt_directory=state['receipt_directory'], timeout_seconds=state['final_timeout'])
                verify_receipt(frozen, report, receipt)
            state.update(stage='export', receipt_sha256=digest(receipt))
            save_state(state_path, state)
        receipt = read_json(final_path)
        if digest(receipt) != state['receipt_sha256']:
            raise ValueError('Final receipt changed.')
        verify_receipt(frozen, report, receipt)
        if state['stage'] == 'export':
            if not model_path.exists():
                print('Export: development-only refit; no test rescoring.')
                export_classification(source, report, receipt, output_path=model_path,
                                      timeout_seconds=state['export_timeout'])
            metadata, _ = inspect_classification(model_path)
            if (metadata['source_search_sha256'] != state['search_sha256']
                    or metadata['final_receipt_sha256'] != state['receipt_sha256']
                    or metadata['pipeline'] != frozen.specification):
                raise ValueError('Existing model does not belong to this workflow.')
            state.update(stage='completed', model_sha256=file_hash(model_path))
            save_state(state_path, state)
        if file_hash(model_path) != state['model_sha256']:
            raise ValueError('Exported model changed.')
        print('Classification workflow completed.')
        print('Selected:', frozen.specification['model']['name'])
        print('Optimize:', report.get('selection_metric', 'f1_macro'))
        print('Reserved test metrics (final evaluation):', receipt['report']['test_metrics'])
        print('Search report:', report_path)
        print('Final receipt:', final_path)
        print('Exported model:', model_path)
        print('Export is a development refit; its test metrics were not measured again.')
        return state
