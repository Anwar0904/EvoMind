"""Trusted local CSV classification export and bounded prediction."""
import hashlib
import json
import io
import math
import os
from pathlib import Path
import tempfile
from uuid import uuid4
from zipfile import ZipFile, ZIP_STORED
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning

from backend.evaluation.csv_final import prepare_csv_final_inputs, classification_implementation
from backend.ml.builder import build_pipeline
from backend.ml.validation import validate_pipeline
from backend.ml.prediction import predict_classification_pipeline
from backend.models.environment import current_model_environment
from backend.models.storage import LocalModelStore
from backend.models.regression import _run, _digest, MAX_MODEL_BYTES, read_prediction_csv


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)


def digest(value):
    return _digest(canonical(value).encode())


def verify_receipt(frozen, report, receipt):
    """Match a converged final attempt to this exact source/search/runtime."""
    try:
        canonical(receipt)
        if (receipt['schema_version'] != '1.0' or receipt['mode'] != 'csv_final_evaluation'
                or receipt['status'] != 'completed'
                or receipt['source_search_sha256'] != frozen.source_search_sha256
                or receipt['selected_pipeline'] != frozen.specification
                or receipt['partition_fingerprints'] != frozen.expected_fingerprints
                or receipt['numeric_columns'] != frozen.numeric_columns
                or receipt['categorical_columns'] != frozen.categorical_columns
                or receipt.get('selection_metric', 'f1_macro') != report.get('selection_metric', 'f1_macro')
                or receipt.get('selection_direction', 'maximize') != 'maximize'
                or receipt['actual_final_fit_evaluations'] != 1
                or receipt['actual_model_calls'] != 0 or receipt['promotion_allowed'] is not False
                or receipt['report']['converged'] is not True
                or receipt['report']['development_rows'] != len(frozen.partition.y_development)
                or receipt['report']['test_rows'] != len(frozen.partition.y_test)):
            raise ValueError('Final receipt does not match this converged CSV search.')
        metrics = receipt['report']['test_metrics']
        if set(metrics) != {'accuracy', 'f1_macro'} or any(
                type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1
                for v in metrics.values()):
            raise ValueError('Invalid final metrics.')
        if (receipt.get('environment') != current_model_environment()
                or receipt.get('implementation_sha256') != classification_implementation()):
            raise ValueError('Final receipt lacks matching runtime/training provenance. '
                             'Do not delete it or repeat final scoring to bypass this check.')
    except (KeyError, TypeError) as exc:
        raise ValueError('Incomplete classification final receipt.') from exc


def validate_predictions(result, rows, classes=None):
    try:
        canonical(result)
        labels = result['classes']
        if (not isinstance(labels, list) or len(labels) < 2
                or any(type(x) not in (str, int, float, bool) for x in labels)
                or len({canonical(x) for x in labels}) != len(labels)
                or (classes is not None and labels != classes)):
            raise ValueError('Invalid classification labels.')
        predictions = result['predictions']
        raw = result['probabilities']
        if not isinstance(raw, list) or any(not isinstance(row, list) or any(
                type(v) not in (int, float) for v in row) for row in raw):
            raise ValueError('Probabilities must be numeric rows.')
        probabilities = np.asarray(raw, dtype=float)
        if (not isinstance(predictions, list) or len(predictions) != rows
                or any(canonical(x) not in {canonical(v) for v in labels} for x in predictions)
                or probabilities.shape != (rows, len(labels))
                or not np.isfinite(probabilities).all()
                or (probabilities < 0).any() or (probabilities > 1).any()
                or not np.allclose(probabilities.sum(axis=1), 1, rtol=0, atol=1e-6)):
            raise ValueError('Invalid classification predictions or probabilities.')
    except (KeyError, TypeError) as exc:
        raise ValueError('Malformed classification prediction result.') from exc


def _fit_worker(sender, spec, X, y, numeric, cats, directory, model_id):
    try:
        pipeline = build_pipeline(spec, numeric_columns=numeric, categorical_columns=cats)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            pipeline.fit(X, y)
        if any(issubclass(w.category, ConvergenceWarning) for w in caught):
            raise ValueError('Export fit did not converge.')
        store = LocalModelStore(directory)
        store.save(pipeline, model_id=model_id)
        restored = store.load_trusted(model_id)
        before = predict_classification_pipeline(pipeline, X.iloc[:5])
        after = predict_classification_pipeline(restored, X.iloc[:5])
        validate_predictions(after, len(X.iloc[:5]))
        if before != after:
            raise ValueError('Serialization roundtrip differs.')
        sender.send({'status': 'completed', 'classes': after['classes']})
    except Exception as exc:
        sender.send({'status': 'failed', 'error_type': type(exc).__name__})
    finally:
        sender.close()


def export_classification(csv_path, report, receipt, *, output_path, timeout_seconds=60):
    destination = Path(output_path)
    if destination.exists():
        raise FileExistsError('Model destination already exists.')
    if type(timeout_seconds) not in (int, float) or not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError('Timeout must be positive and finite.')
    frozen = prepare_csv_final_inputs(csv_path, report)
    verify_receipt(frozen, report, receipt)
    X, y = frozen.partition.X_development, frozen.partition.y_development
    model_id = str(uuid4())
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix='.classification-export-') as tmp:
        outcome = _run(_fit_worker, (frozen.specification, X, y, frozen.numeric_columns,
                      frozen.categorical_columns, tmp, model_id), timeout_seconds)
        model = (Path(tmp) / (model_id + '.zip')).read_bytes()
        if len(model) > MAX_MODEL_BYTES:
            raise ValueError('Model exceeds artifact limit.')
        manifest = LocalModelStore(tmp).inspect(model_id)
        metadata = {'schema_version': '1.0', 'mode': 'csv_classification_model',
                    'model_id': model_id, 'model_sha256': _digest(model),
                    'model_manifest_sha256': digest(manifest), 'environment': current_model_environment(),
                    'pipeline': frozen.specification, 'classes': outcome['classes'],
                    'selection_metric': report.get('selection_metric', 'f1_macro'),
                    'selection_direction': 'maximize', 'source_search_sha256': frozen.source_search_sha256,
                    'final_receipt_sha256': digest(receipt),
                    'source_csv_sha256': report['data_provenance']['source_sha256'],
                    'target_column': report['data_provenance']['target_column'],
                    'feature_columns': list(X.columns), 'numeric_columns': frozen.numeric_columns,
                    'categorical_columns': frozen.categorical_columns, 'training_rows': len(X),
                    'training_scope': 'development_only', 'test_rescored': False,
                    'export_method': 'development_refit_after_final_evaluation',
                    'refit_model_test_metrics': None, 'promotion_allowed': False}
        pending = Path(tmp) / 'bundle.zip'
        with pending.open('wb') as stream:
            with ZipFile(stream, 'w', ZIP_STORED) as archive:
                archive.writestr('metadata.json', canonical(metadata))
                archive.writestr('model.zip', model)
            stream.flush()
            os.fsync(stream.fileno())
        inspect_classification(pending)
        os.link(pending, destination)
    return metadata


def inspect_classification(path):
    """Check integrity without executing serialized Python objects."""
    with Path(path).open('rb') as stream:
        payload = stream.read(MAX_MODEL_BYTES + 1024 * 1024 + 1)
    if len(payload) > MAX_MODEL_BYTES + 1024 * 1024:
        raise ValueError('Bundle exceeds size limit.')
    with ZipFile(io.BytesIO(payload)) as archive:
        if sorted(archive.namelist()) != ['metadata.json', 'model.zip']:
            raise ValueError('Unexpected bundle entries.')
        for entry in archive.infolist():
            limit = 1024 * 1024 if entry.filename == 'metadata.json' else MAX_MODEL_BYTES
            if entry.file_size > limit:
                raise ValueError('Expanded bundle exceeds size limit.')
        metadata = json.loads(archive.read('metadata.json'))
        model = archive.read('model.zip')
    try:
        canonical(metadata)
        if (metadata['schema_version'] != '1.0' or metadata['mode'] != 'csv_classification_model'
                or metadata['model_sha256'] != _digest(model) or validate_pipeline(metadata['pipeline'])
                or metadata['environment'] != current_model_environment()
                or metadata['selection_metric'] not in ('f1_macro', 'accuracy')
                or metadata['selection_direction'] != 'maximize'
                or metadata['training_scope'] != 'development_only' or metadata['test_rescored'] is not False):
            raise ValueError('Bundle metadata, runtime or checksum differs.')
        names, numeric, cats = (metadata[k] for k in ('feature_columns', 'numeric_columns', 'categorical_columns'))
        if (not all(isinstance(v, list) for v in (names, numeric, cats)) or not names
                or any(not isinstance(n, str) or not n for n in names + numeric + cats)
                or len(set(names)) != len(names) or len(set(numeric + cats)) != len(numeric + cats)
                or set(names) != set(numeric + cats) or metadata['target_column'] in names):
            raise ValueError('Invalid feature schema.')
        labels = metadata['classes']
        validate_predictions({'classes': labels, 'predictions': [labels[0]],
                              'probabilities': [[1.] + [0.] * (len(labels) - 1)]}, 1)
        with ZipFile(io.BytesIO(model)) as inner:
            if sorted(inner.namelist()) != ['manifest.json', 'pipeline.joblib'] or any(
                    x.file_size > MAX_MODEL_BYTES for x in inner.infolist()):
                raise ValueError('Unexpected inner model contents or size.')
        with tempfile.TemporaryDirectory() as tmp:
            store = LocalModelStore(tmp)
            store._path(metadata['model_id']).write_bytes(model)
            if digest(store.inspect(metadata['model_id'])) != metadata['model_manifest_sha256']:
                raise ValueError('Inner manifest differs.')
        return metadata, model
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError('Incomplete classification model metadata.') from exc


def _predict_worker(sender, model, metadata, X):
    try:
        with tempfile.TemporaryDirectory() as tmp:
            store = LocalModelStore(tmp)
            store._path(metadata['model_id']).write_bytes(model)
            pipeline = store.load_trusted(metadata['model_id'],
                expected_manifest_sha256=metadata['model_manifest_sha256'])
            if list(pipeline.feature_names_in_) != metadata['feature_columns']:
                raise ValueError('Fitted feature schema differs.')
            result = predict_classification_pipeline(pipeline, X)
            validate_predictions(result, len(X), metadata['classes'])
            sender.send({'status': 'completed', **result})
    except Exception as exc:
        sender.send({'status': 'failed', 'error_type': type(exc).__name__})
    finally:
        sender.close()


def predict_classification_csv(model_path, csv_path, *, trusted=False, timeout_seconds=60):
    if trusted is not True:
        raise ValueError('Only load your own trusted local model; joblib can execute code.')
    metadata, model = inspect_classification(model_path)
    X, source_hash = read_prediction_csv(csv_path, metadata)
    result = _run(_predict_worker, (model, metadata, X), timeout_seconds)
    validate_predictions(result, len(X), metadata['classes'])
    return {'schema_version': '1.0', 'mode': 'csv_classification_predictions',
            'model_id': metadata['model_id'], 'model_sha256': metadata['model_sha256'],
            'input_sha256': source_hash, 'target_column': metadata['target_column'], 'row_count': len(X),
            **{name: result[name] for name in ('classes', 'predictions', 'probabilities')}}
