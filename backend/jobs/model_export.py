"""Confirmed development refit, persistent no-retry journal, trusted local bundle."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading

from backend.jobs.csv_search import lock, write_json
from backend.jobs.final_evaluation import checked_read, inputs, view as final_view
from backend.jobs.search_worker import ROOT, kill_tree, parent_watchdog
from backend.jobs.search_results import ResultsNotReady

FIT_TIMEOUT = 60
WALL_TIMEOUT = 90
MAX_BUNDLE_BYTES = 257 * 1024 * 1024


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def context(directory, receipts):
    if final_view(directory, receipts)['status'] != 'completed':
        raise ResultsNotReady('A completed final receipt is required.')
    report, task, _, search_hash, path = inputs(directory, receipts)
    receipt = checked_read(path)
    return report, task, receipt, {'source_search_sha256': search_hash,
                                  'final_receipt_sha256': digest(receipt)}


def bundle_bytes(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError('Unavailable bundle.')
    with path.open('rb') as stream:
        content = stream.read(MAX_BUNDLE_BYTES + 1)
    if len(content) > MAX_BUNDLE_BYTES:
        raise ValueError('Oversized bundle.')
    return content


def view(directory, receipts):
    report, task, _, identity = context(directory, receipts)
    response = dict(job_id=directory.name, task=task, status='not_started',
                    actual_export_fit_evaluations=None, actual_model_calls=0,
                    training_scope='development_only', test_rescored=False,
                    refit_model_test_metrics=None, promotion_allowed=False,
                    model_exported=False, model_id=None, bundle_sha256=None,
                    size_bytes=None, download_url=None,
                    detail='Explicit confirmation is required for a development refit.')
    journal, bundle = directory / 'export-attempt.json', directory / 'model-export.zip'
    state = None
    if journal.exists() or journal.is_symlink():
        state = checked_read(journal)
        if any(state.get(k) != v for k, v in identity.items()) or state.get('status') not in (
                'reserved', 'finished', 'failed', 'timed_out'):
            raise ValueError('Export attempt identity differs.')
        response.update(status='failed' if state['status'] == 'finished' else state['status'],
                        detail='Export attempt reserved or ended; no automatic refit retry is allowed.')
    if bundle.exists() or bundle.is_symlink():
        if state is None:
            raise ValueError('Unclaimed export artifact.')
        raw = bundle_bytes(bundle)
        # Inspect a snapshot, never deserialize joblib during GET/download.
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            snapshot = Path(tmp) / 'bundle.zip'
            snapshot.write_bytes(raw)
            if task == 'classification':
                from backend.models.csv_classification import inspect_classification
                metadata, _ = inspect_classification(snapshot)
            else:
                from backend.models.regression import inspect_regression
                metadata, _ = inspect_regression(snapshot)
        p = report['data_provenance']
        partition = p['partition']
        development_rows = (partition['development_rows'] if task == 'classification' else
                            len(partition['train_indices']) + len(partition['validation_indices']))
        if (any(metadata.get(k) != v for k, v in identity.items())
                or metadata.get('source_csv_sha256') != p['source_sha256']
                or metadata.get('pipeline') != report['result']['best_pipeline']
                or metadata.get('target_column') != p['target_column']
                or metadata.get('training_rows') != development_rows
                or metadata.get('export_method') != 'development_refit_after_final_evaluation'
                or metadata.get('refit_model_test_metrics') is not None
                or metadata.get('promotion_allowed') is not False):
            raise ValueError('Bundle provenance differs.')
        response.update(status='completed', actual_export_fit_evaluations=1,
                        model_exported=True, model_id=metadata['model_id'],
                        bundle_sha256=hashlib.sha256(raw).hexdigest(), size_bytes=len(raw),
                        download_url=f'/api/v1/searches/{directory.name}/model-export/download',
                        detail='Development refit saved. Reserved test was not rescored; its scores do not measure this refit.')
    return response


def download(directory, receipts):
    current = view(directory, receipts)
    if current['status'] != 'completed':
        raise ResultsNotReady('No completed export.')
    raw = bundle_bytes(directory / 'model-export.zip')
    if hashlib.sha256(raw).hexdigest() != current['bundle_sha256']:
        raise ValueError('Bundle changed during download.')
    return raw, current


def submit(directory, receipts, command=None):
    """command is test-only injection, never accepted from HTTP."""
    directory, receipts = directory.absolute(), receipts.absolute()
    lock_path = directory.parent / '.api-export.lock'
    if lock_path.is_symlink():
        raise ValueError('Invalid export lock.')
    with lock(lock_path):
        current = view(directory, receipts)
        if current['status'] != 'not_started':
            return current
        _, _, _, identity = context(directory, receipts)
        state = {**identity, 'status': 'reserved'}
        journal = directory / 'export-attempt.json'
        with journal.open('x') as stream:
            json.dump(state, stream)
            stream.flush()
            os.fsync(stream.fileno())
        process = None
        try:
            args = command or [sys.executable, '-B', '-m', 'backend.jobs.model_export',
                               str(directory), str(receipts)]
            process = subprocess.Popen(args, cwd=ROOT, stdin=subprocess.PIPE,
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                       start_new_session=True)
            process.wait(timeout=WALL_TIMEOUT)
            state['status'] = 'finished' if process.returncode == 0 else 'failed'
        except subprocess.TimeoutExpired:
            state['status'] = 'timed_out'
        except OSError:
            state['status'] = 'failed'
        finally:
            if process is not None:
                kill_tree(process.pid)
                process.wait()
                process.stdin.close()
        write_json(journal, state)
        return view(directory, receipts)


def execute(directory, receipts):
    threading.Thread(target=parent_watchdog, daemon=True).start()
    report, task, receipt, identity = context(directory, receipts)
    if checked_read(directory / 'export-attempt.json') != {**identity, 'status': 'reserved'}:
        raise ValueError('Missing export reservation.')
    output = directory / 'model-export.zip'
    if output.exists() or output.is_symlink():
        raise ValueError('Export already exists.')
    if task == 'classification':
        from backend.models.csv_classification import export_classification as export
    else:
        from backend.models.regression import export_regression as export
    export(directory / 'source.csv', report, receipt, output_path=output,
           timeout_seconds=FIT_TIMEOUT)


if __name__ == '__main__':
    execute(Path(sys.argv[1]), Path(sys.argv[2]))
