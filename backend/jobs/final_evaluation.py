"""Explicit, bounded final scoring using the existing CLI receipt stores.

The API journal is an additional no-retry guard, not a replacement receipt.
All callers must preserve journals and receipts, including failed attempts.
"""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import threading

from backend.jobs.csv_search import lock, read_json, write_json
from backend.jobs.search_results import results
from backend.jobs.search_worker import ROOT, kill_tree, parent_watchdog

FIT_TIMEOUT = 60
WALL_TIMEOUT = 90


def checked_read(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError('Unavailable record.')
    return read_json(path)


def inputs(directory, receipts):
    results(directory)  # Validate saved controls, identity, winner and accounting.
    report = checked_read(directory / 'report.json')
    source = directory / 'source.csv'
    if source.is_symlink() or not source.is_file() or source.stat().st_size > 10 * 1024 * 1024:
        raise ValueError('Unavailable source.')
    if hashlib.sha256(source.read_bytes()).hexdigest() != report['data_provenance']['source_sha256']:
        raise ValueError('Source changed.')
    task = 'regression' if report['mode'] == 'bounded_csv_regression_search' else 'classification'
    if task == 'classification':
        from backend.evaluation.csv_final import prepare_csv_final_inputs
        frozen = prepare_csv_final_inputs(source, report)
        digest = frozen.source_search_sha256
        path = receipts / 'csv_final' / (digest + '.json')
    else:
        from backend.evaluation.regression_final import _hash
        frozen = None
        digest = _hash(report)
        p = report['data_provenance']
        holdout = _hash({'source_sha256': p['source_sha256'], 'target': p['target_column'],
                         'test_indices': sorted(p['partition']['reserved_test_indices'])})
        path = receipts / 'csv_regression_final' / (holdout + '.json')
    if path.parent.is_symlink() or receipts.is_symlink() or path.is_symlink():
        raise ValueError('Receipt links are not supported.')
    return report, task, frozen, digest, path


def view(directory, receipts):
    report, task, frozen, digest, path = inputs(directory, receipts)
    response = dict(job_id=directory.name, task=task, status='not_started',
                    score_scope='reserved_test', actual_final_fit_evaluations=None,
                    actual_model_calls=0, model_exported=False, promotion_allowed=False,
                    test_metrics=None, detail='Explicit confirmation is required before final scoring.')
    journal = directory / 'final-attempt.json'
    if journal.exists() or journal.is_symlink():
        state = checked_read(journal)
        if state['source_search_sha256'] != digest or state['status'] not in ('reserved', 'finished', 'failed', 'timed_out'):
            raise ValueError('Final attempt identity mismatch.')
        response.update(status='failed' if state['status'] == 'finished' else state['status'], detail='Attempt reserved or ended; it will never automatically retry. Fit count may be unknown.')
    if path.exists():
        receipt = checked_read(path)
        if receipt.get('source_search_sha256') != digest:
            response.update(status='blocked', detail='This holdout already has a receipt for another search. No new scoring is allowed.')
        elif receipt.get('status') != 'completed':
            response.update(status='blocked', detail='An existing unfinished or failed receipt prevents another attempt.')
        else:
            if type(receipt.get('actual_model_calls')) is not int or receipt['actual_model_calls'] != 0:
                raise ValueError('Invalid final model-call accounting.')
            if task == 'classification':
                from backend.models.csv_classification import verify_receipt
                verify_receipt(frozen, report, receipt)
                metrics = receipt['report']['test_metrics']
            else:
                from backend.models.regression import _verify_receipt
                _verify_receipt(report, receipt)
                metrics = receipt['test_metrics']
            response.update(status='completed', test_metrics=metrics, actual_final_fit_evaluations=1,
                            detail='Reserved-test evaluation completed. Do not use these scores to tune or select models.')
    return response


def submit(directory, receipts, command=None):
    """Synchronous POST, at most 90 seconds in its isolated subprocess.

    command is only a test injection. Never accept commands or paths from HTTP.
    """
    directory, receipts = directory.resolve(), receipts.absolute()
    with lock(receipts / '.api-final.lock'):
        current = view(directory, receipts)
        if current['status'] != 'not_started':
            return current
        _, _, _, digest, _ = inputs(directory, receipts)
        journal = directory / 'final-attempt.json'
        # Lock serializes API callers; exclusive claim survives parent death.
        import json
        state = {'source_search_sha256': digest, 'status': 'reserved'}
        with journal.open('x') as stream:
            json.dump(state, stream)
            stream.flush()
            os.fsync(stream.fileno())
        process = None
        try:
            args = command or [sys.executable, '-B', '-m', 'backend.jobs.final_evaluation',
                               str(directory), str(receipts)]
            process = subprocess.Popen(args, cwd=ROOT, stdin=subprocess.PIPE,
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                       start_new_session=True)
            process.wait(timeout=WALL_TIMEOUT)
            if process.returncode != 0:
                state['status'] = 'failed'
        except subprocess.TimeoutExpired:
            state['status'] = 'timed_out'
        except OSError:
            state['status'] = 'failed'
        finally:
            if process is not None:
                kill_tree(process.pid)
                process.wait()
                process.stdin.close()
        # A valid receipt remains authoritative even if response publication failed.
        if state['status'] == 'reserved':
            state['status'] = 'finished'  # receipt determines successful completion
        write_json(journal, state)
        return view(directory, receipts)


def execute(directory, receipts):
    threading.Thread(target=parent_watchdog, daemon=True).start()
    report, task, _, digest, path = inputs(directory, receipts)
    state = checked_read(directory / 'final-attempt.json')
    if state != {'source_search_sha256': digest, 'status': 'reserved'}:
        raise ValueError('Missing final attempt reservation.')
    if task == 'classification':
        from backend.evaluation.csv_final import run_csv_final_evaluation
        run_csv_final_evaluation(directory / 'source.csv', report,
                                 receipt_directory=path.parent, timeout_seconds=FIT_TIMEOUT)
    else:
        from backend.evaluation.regression_final import evaluate_regression_final
        evaluate_regression_final(directory / 'source.csv', report,
                                  output_dir=path.parent, timeout_seconds=FIT_TIMEOUT)


if __name__ == '__main__':
    execute(Path(sys.argv[1]), Path(sys.argv[2]))
