"""One local queue consumer with isolated, wall-clock-bounded search processes."""
import argparse
import hashlib
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

from backend.jobs.csv_search import (
    Busy, SearchRequest, lock, read_json, write_json, set_status,
)

ROOT = Path(__file__).resolve().parents[2]


def kill_tree(pid):
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def parent_watchdog():
    # The queue consumer keeps stdin open. If it crashes, EOF stops this entire
    # process group, including any spawned fit worker. Never restart the job.
    while os.read(0, 1):
        pass
    kill_tree(os.getpid())
    os._exit(1)


def execute(directory):
    threading.Thread(target=parent_watchdog, daemon=True).start()
    config = read_json(directory / 'request.json')
    request = SearchRequest.model_validate(config['settings'])
    source = directory / 'source.csv'
    if hashlib.sha256(source.read_bytes()).hexdigest() != request.source_sha256:
        raise ValueError('Source changed.')
    controls = dict(target_column=request.target, numeric_columns=request.numeric_columns,
                    selection_metric=request.metric, strategy=request.strategy,
                    max_evaluations=request.max_evaluations, timeout_seconds=request.fit_timeout,
                    search_timeout_seconds=request.search_timeout)
    if request.task == 'regression':
        from backend.evolution.regression_search import run_csv_regression_search
        report = run_csv_regression_search(source, **controls)
    else:
        from backend.evolution.csv_search import run_csv_classification_search
        reference = read_json(ROOT / 'contracts/examples/pipeline.v1.json')
        reference['model']['hyperparameters']['max_iter'] = 5000
        report = run_csv_classification_search(source, reference, **controls)
    from backend.evolution.environment import current_search_environment
    from backend.experiments.provenance import collect_code_provenance
    from datetime import datetime, timezone
    report.update(search_environment=current_search_environment(),
                  code_provenance=collect_code_provenance(ROOT), provider_requested=None,
                  recorded_at=datetime.now(timezone.utc).isoformat())
    if report['actual_model_calls'] != 0 or report['actual_fit_evaluations'] > request.max_evaluations:
        raise ValueError('Search exceeded controls.')
    if report['reserved_test_evaluation'] != 'not_performed':
        raise ValueError('Unexpected test evaluation.')
    if (directory / 'report.json').exists():
        raise ValueError('Existing report must not be overwritten.')
    write_json(directory / 'report.json', report)
    if read_json(directory / 'report.json') != report:
        raise ValueError('Report readback mismatch.')


def run_job(directory, command=None):
    """Caller must hold the store worker lock. command is a test-only injection."""
    request = SearchRequest.model_validate(read_json(directory / 'request.json')['settings'])
    set_status(directory, 'running', 'Bounded development search is running.')
    started = time.monotonic()
    process = None
    try:
        command = command or [sys.executable, '-B', '-m', 'backend.jobs.search_worker', '--execute', str(directory)]
        process = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.PIPE,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                   start_new_session=os.name != 'nt')
        remaining = max(0.001, request.search_timeout - (time.monotonic() - started))
        process.wait(timeout=remaining)
        if process.returncode != 0:
            set_status(directory, 'failed', 'Search worker failed. No automatic retry.')
            return
        report = read_json(directory / 'report.json')
        if (type(report['actual_fit_evaluations']) is not int
                or not 0 <= report['actual_fit_evaluations'] <= request.max_evaluations
                or report['actual_model_calls'] != 0
                or report['reserved_test_evaluation'] != 'not_performed'):
            raise ValueError('Invalid result.')
        winner = report['result'].get('best_pipeline')
        set_status(directory, 'completed' if winner else 'failed',
                   'Search report saved; reserved test not evaluated.' if winner else 'No successful candidate; report retained.', report)
    except subprocess.TimeoutExpired:
        set_status(directory, 'timed_out', 'Wall-clock deadline reached. Fit count is unknown; no automatic retry.')
    except (OSError, ValueError, KeyError, TypeError):
        set_status(directory, 'failed', 'Search could not produce a valid report. No automatic retry.')
    finally:
        if process is not None:
            # Also remove any remaining grandchildren after a failed worker.
            if os.name != 'nt' or process.poll() is None:
                kill_tree(process.pid)
            process.wait()
            process.stdin.close()


def consume(root, once=False):
    if os.name == 'nt':
        raise RuntimeError('The local search worker currently requires macOS or Linux.')
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    with lock(root / '.worker.lock'):
        # A previous consumer died. Preserve artifacts and never repeat fits.
        for directory in sorted(root.iterdir()):
            if directory.is_dir() and not directory.name.startswith('.') and not directory.is_symlink():
                if read_json(directory / 'status.json')['status'] == 'running':
                    set_status(directory, 'interrupted', 'Previous worker stopped. No automatic retry; fit count unknown.')
        while True:
            queued = []
            for directory in root.iterdir():
                if directory.is_dir() and not directory.name.startswith('.') and not directory.is_symlink():
                    state = read_json(directory / 'status.json')
                    if state['status'] == 'queued':
                        queued.append((state['created_at'], directory))
            if queued:
                directory = min(queued)[1]
                run_job(directory)
                print(f"Search {directory.name}: {read_json(directory / 'status.json')['status']}", flush=True)
            if once:
                return
            if not queued:
                time.sleep(0.5)


def main():
    parser = argparse.ArgumentParser(description='Consume the private local CSV search queue; one worker per store.')
    parser.add_argument('--jobs-dir', type=Path, default=Path(os.environ.get('EVOMIND_SEARCH_DIR', 'artifacts/search_jobs')))
    parser.add_argument('--once', action='store_true', help='Process at most one queued job and exit.')
    parser.add_argument('--execute', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if os.name == 'nt':
        parser.exit(1, 'The local search worker currently requires macOS or Linux.\n')
    if args.execute:
        execute(args.execute)
    else:
        try:
            consume(args.jobs_dir, args.once)
        except Busy:
            parser.exit(1, 'Another search worker is using this queue.\n')
        except KeyboardInterrupt:
            parser.exit(0, 'Worker stopped. Interrupted jobs are not retried.\n')


if __name__ == '__main__':
    main()
