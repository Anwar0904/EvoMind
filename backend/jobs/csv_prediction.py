"""Predict with a verified server-owned export; no training or holdout scoring."""
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import threading

from backend.jobs.csv_search import lock
from backend.jobs.model_export import download
from backend.jobs.search_worker import ROOT, kill_tree, parent_watchdog

MAX_ROWS = 10000
MAX_RESULT_BYTES = 32 * 1024 * 1024
WALL_TIMEOUT = 90


class InvalidCSV(ValueError):
    pass


def inspect(path, task):
    if task == 'classification':
        from backend.models.csv_classification import inspect_classification
        return inspect_classification(path)[0]
    from backend.models.regression import inspect_regression
    return inspect_regression(path)[0]


def schema(directory, receipts):
    raw, state = download(directory, receipts)
    with tempfile.TemporaryDirectory() as tmp:
        model = Path(tmp) / 'model.zip'
        model.write_bytes(raw)
        metadata = inspect(model, state['task'])
    return {'job_id': directory.name, 'task': state['task'], 'model_id': state['model_id'],
            'bundle_sha256': state['bundle_sha256'], 'feature_columns': metadata['feature_columns'],
            'target_column': metadata['target_column'], 'max_rows': MAX_ROWS,
            'max_bytes': 10 * 1024 * 1024}


def run(directory, receipts, content):
    lock_path = directory.parent / '.api-prediction.lock'
    if lock_path.is_symlink():
        raise ValueError('Invalid prediction lock.')
    with lock(lock_path), tempfile.TemporaryDirectory(prefix='evomind-predict-') as tmp:
        folder = Path(tmp)
        raw, state = download(directory, receipts)
        model = folder / 'model.zip'
        model.write_bytes(raw)
        metadata = inspect(model, state['task'])
        source = folder / 'input.csv'
        source.write_bytes(content)
        from backend.models.regression import read_prediction_csv
        try:
            X, input_hash = read_prediction_csv(source, metadata)
            if len(X) > MAX_ROWS or len(X) * len(metadata.get('classes', [0])) > 1_000_000:
                raise ValueError('Prediction result exceeds limits.')
        except (ValueError, UnicodeError, csv.Error, TypeError):
            raise InvalidCSV('Use the exact input columns without the target, valid numeric values, and 1–10000 rows. Classification results must fit the probability-cell limit.') from None
        process = None
        try:
            process = subprocess.Popen(
                [sys.executable, '-B', '-m', 'backend.jobs.csv_prediction', str(folder), state['task']],
                cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL, start_new_session=True)
            process.wait(timeout=WALL_TIMEOUT)
            if process.returncode != 0:
                raise RuntimeError('Prediction worker failed.')
        finally:
            if process is not None:
                kill_tree(process.pid)
                process.wait()
                process.stdin.close()
        with (folder / 'result.json').open('rb') as stream:
            result_bytes = stream.read(MAX_RESULT_BYTES + 1)
        if len(result_bytes) > MAX_RESULT_BYTES:
            raise ValueError('Prediction result exceeds limit.')
        result = json.loads(result_bytes)
        if (result['row_count'] != len(X) or result['model_id'] != state['model_id']
                or result['input_sha256'] != input_hash
                or result['model_sha256'] != metadata['model_sha256']):
            raise ValueError('Prediction identity mismatch.')
        if state['task'] == 'classification':
            from backend.models.csv_classification import validate_predictions
            validate_predictions(result, len(X), metadata['classes'])
        elif (len(result['predictions']) != len(X) or any(
                type(n) not in (int, float) or not math.isfinite(n) for n in result['predictions'])):
            raise ValueError('Invalid regression predictions.')
        return {**result, 'job_id': directory.name, 'task': state['task'],
                'bundle_sha256': hashlib.sha256(raw).hexdigest(),
                'actual_fit_evaluations': 0, 'actual_model_calls': 0, 'test_rescored': False}


def execute(folder, task):
    threading.Thread(target=parent_watchdog, daemon=True).start()
    if task == 'classification':
        from backend.models.csv_classification import predict_classification_csv as predict
    elif task == 'regression':
        from backend.models.regression import predict_regression_csv as predict
    else:
        raise ValueError('Invalid task.')
    result = predict(folder / 'model.zip', folder / 'input.csv', trusted=True, timeout_seconds=60)
    with (folder / 'result.json').open('x') as stream:
        json.dump(result, stream, allow_nan=False)


if __name__ == '__main__':
    execute(Path(sys.argv[1]), sys.argv[2])
