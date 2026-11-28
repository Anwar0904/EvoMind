"""Trusted local regression bundles and bounded CSV inference.

Joblib is executable serialization. Integrity checks do not authenticate a
bundle; only load models created by your own trusted local training.
"""
import csv
import hashlib
import io
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import tempfile
from time import monotonic
from uuid import uuid4
from zipfile import ZipFile, ZIP_STORED

import numpy as np
import pandas as pd

from backend.data.regression_csv import _prepare_regression_frame
from backend.ml.selection_metrics import resolve_metric, metric_direction
from backend.evaluation.regression_final import _hash, _json, _metrics, _validate
from backend.ml.regression import build_regression_pipeline, validate_regression_pipeline
from backend.models.environment import current_model_environment
from backend.models.storage import LocalModelStore

MAX_MODEL_BYTES = 256 * 1024 * 1024


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _run(target, args, timeout):
    if type(timeout) not in (float, int) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Timeout must be positive and finite.")
    ctx = mp.get_context("spawn")
    receiver, sender = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=target, args=(sender, *args))
    deadline = monotonic() + timeout
    try:
        proc.start()
        sender.close()
        remaining = deadline - monotonic()
        if remaining <= 0 or not receiver.poll(remaining):
            raise TimeoutError("Worker exceeded its time budget.")
        try:
            result = receiver.recv()
        except EOFError as exc:
            raise RuntimeError("Worker exited without a result.") from exc
        if result["status"] != "completed":
            raise RuntimeError("Worker failed: " + result["error_type"])
        return result
    finally:
        if proc.pid is not None:
            proc.join(0.1)
            if proc.is_alive():
                proc.terminate()
                proc.join(2)
            if proc.is_alive():
                proc.kill()
                proc.join()
            proc.close()
        receiver.close()
        sender.close()


def _fit_worker(sender, spec, X, y, numeric, categorical, directory, model_id):
    try:
        pipeline = build_regression_pipeline(spec, numeric, categorical)
        pipeline.fit(X, y)
        store = LocalModelStore(directory)
        store.save(pipeline, model_id=model_id)
        restored = store.load_trusted(model_id)
        # Serialization fidelity check on development rows, never on holdout.
        before = pipeline.predict(X.iloc[:5])
        after = restored.predict(X.iloc[:5])
        if not np.isfinite(after).all() or not np.array_equal(before, after):
            raise ValueError("Model roundtrip differs.")
        sender.send({"status": "completed"})
    except Exception as exc:
        sender.send({"status": "failed", "error_type": type(exc).__name__})
    finally:
        sender.close()


def _verify_receipt(report, receipt):
    try:
        receipt = json.loads(_json(receipt))
        p = report["data_provenance"]
        part = p["partition"]
        if (receipt["schema_version"] != "1.0"
                or receipt["mode"] != "csv_regression_final_evaluation"
                or receipt["task_type"] != "regression" or receipt["status"] != "completed"
                or receipt["selection_metric"] != "validation_" + report["selection_metric"]
                or receipt["source_search_sha256"] != _hash(report)
                or _json(receipt["pipeline"]) != _json(report["result"]["best_pipeline"])
                or _json(receipt["data_provenance"]) != _json(p)
                or receipt["test_used_for_selection"] is not False
                or receipt["promotion_allowed"] is not False
                or receipt["model_exported"] is not False
                or receipt["development_rows"] != len(part["train_indices"]) + len(part["validation_indices"])
                or receipt["test_rows"] != len(part["reserved_test_indices"])
                or receipt["holdout_id"] != _hash({
                    "source_sha256": p["source_sha256"], "target": p["target_column"],
                    "test_indices": sorted(part["reserved_test_indices"])})):
            raise ValueError("Final receipt does not match the selected search.")
        _metrics(receipt["test_metrics"])
        env = current_model_environment()
        recorded = receipt["environment"]
        if (recorded["python"] != env["python"] or any(
                recorded["packages"][name] != env["packages"][name]
                for name in ("numpy", "pandas", "scikit-learn"))):
            raise ValueError("Final evaluation environment differs from this runtime.")
        root = Path(__file__).resolve().parents[2]
        for name in ("backend/data/regression_csv.py", "backend/ml/regression.py"):
            if receipt["implementation_sha256"][name] != _digest((root / name).read_bytes()):
                raise ValueError("Training implementation differs from final evaluation.")
        return receipt
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError("Incomplete final receipt.") from exc


def export_regression(csv_path, search_report, final_receipt, *, output_path, timeout_seconds=60):
    """Refit on development ONLY, without rescoring or modifying the final receipt."""
    destination = Path(output_path)
    if destination.exists():
        raise FileExistsError("Model destination already exists.")
    if type(timeout_seconds) not in (int, float) or not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("Timeout must be positive and finite.")
    report = _validate(search_report)
    receipt = _verify_receipt(report, final_receipt)
    p = report["data_provenance"]
    X, y, cats, actual = _prepare_regression_frame(
        csv_path, target_column=p["target_column"], numeric_columns=p["numeric_columns"],
        **{key: report["controls"][key] for key in (
            "test_seed", "validation_seed", "test_fraction", "validation_fraction")})
    if _json(actual) != _json(p):
        raise ValueError("Source CSV or partitions differ from saved search.")
    parts = p["partition"]
    dev = parts["train_indices"] + parts["validation_indices"]
    model_id = str(uuid4())
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Only development rows cross the worker boundary.
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".regression-export-") as tmp:
        _run(_fit_worker, (report["result"]["best_pipeline"], X.iloc[dev], y.iloc[dev],
                          p["numeric_columns"], cats, tmp, model_id), timeout_seconds)
        model = (Path(tmp) / (model_id + ".zip")).read_bytes()
        if len(model) > MAX_MODEL_BYTES:
            raise ValueError("Model exceeds local artifact limit.")
        manifest = LocalModelStore(tmp).inspect(model_id)
        metadata = {
            "schema_version": "1.0", "mode": "csv_regression_model",
            "model_id": model_id, "model_sha256": _digest(model),
            "model_manifest_sha256": _digest(json.dumps(manifest, sort_keys=True,
                separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()),
            "environment": current_model_environment(),
            "pipeline": report["result"]["best_pipeline"],
            "selection_metric": report["selection_metric"],
            "selection_direction": report["selection_direction"],
            "source_search_sha256": _hash(report), "final_receipt_sha256": _hash(receipt),
            "source_csv_sha256": p["source_sha256"], "target_column": p["target_column"],
            "feature_columns": list(X.columns), "numeric_columns": p["numeric_columns"],
            "categorical_columns": cats, "training_rows": len(dev),
            "training_scope": "development_only", "test_rescored": False,
            "export_method": "development_refit_after_final_evaluation",
            "refit_model_test_metrics": None, "promotion_allowed": False,
        }
        pending = Path(tmp) / "bundle.zip"
        with pending.open("wb") as stream:
            with ZipFile(stream, "w", compression=ZIP_STORED) as archive:
                archive.writestr("metadata.json", _json(metadata))
                archive.writestr("model.zip", model)
            stream.flush()
            os.fsync(stream.fileno())
        inspect_regression(pending)
        os.link(pending, destination)  # Atomic exclusive publication; never overwrite.
    return metadata


def inspect_regression(path):
    """Verify bundle bytes and metadata without deserializing Python objects."""
    with Path(path).open("rb") as stream:
        payload = stream.read(MAX_MODEL_BYTES + 1024 * 1024 + 1)
    if len(payload) > MAX_MODEL_BYTES + 1024 * 1024:
        raise ValueError("Bundle exceeds size limit.")
    with ZipFile(io.BytesIO(payload)) as archive:
        if sorted(archive.namelist()) != ["metadata.json", "model.zip"]:
            raise ValueError("Unexpected bundle contents.")
        for entry in archive.infolist():
            limit = 1024 * 1024 if entry.filename == "metadata.json" else MAX_MODEL_BYTES
            if entry.file_size > limit:
                raise ValueError("Expanded bundle exceeds size limit.")
        metadata = json.loads(archive.read("metadata.json"))
        model = archive.read("model.zip")
    try:
        _json(metadata)
        if (metadata["schema_version"] != "1.0" or metadata["mode"] != "csv_regression_model"
                or metadata["model_sha256"] != _digest(model)
                or not validate_regression_pipeline(metadata["pipeline"])
                or metadata["environment"] != current_model_environment()
                or metadata["training_scope"] != "development_only"
                or metadata["test_rescored"] is not False):
            raise ValueError("Invalid bundle, checksum or runtime mismatch.")
        if "selection_metric" in metadata or "selection_direction" in metadata:
            metric = resolve_metric("regression", metadata.get("selection_metric"))
            if (metadata.get("selection_metric") != metric
                    or metadata.get("selection_direction") != metric_direction(metric)):
                raise ValueError("Invalid model selection metric.")
        names = metadata["feature_columns"]
        numeric, cats = metadata["numeric_columns"], metadata["categorical_columns"]
        if (not all(isinstance(v, list) for v in (names, numeric, cats))
                or not names or any(not isinstance(n, str) or not n for n in names + numeric + cats)
                or len(set(names)) != len(names) or len(set(numeric + cats)) != len(numeric + cats)
                or set(names) != set(numeric + cats) or metadata["target_column"] in names):
            raise ValueError("Invalid model feature schema.")
        with ZipFile(io.BytesIO(model)) as inner:
            if sorted(inner.namelist()) != ["manifest.json", "pipeline.joblib"]:
                raise ValueError("Unexpected inner model contents.")
            if any(i.file_size > MAX_MODEL_BYTES for i in inner.infolist()):
                raise ValueError("Expanded model exceeds size limit.")
        # Existing storage verifies inner identity, environment and payload checksum.
        with tempfile.TemporaryDirectory() as tmp:
            store = LocalModelStore(tmp)
            path = store._path(metadata["model_id"])
            path.write_bytes(model)
            manifest = store.inspect(metadata["model_id"])
            digest = _digest(json.dumps(manifest, sort_keys=True, separators=(",", ":"),
                                       ensure_ascii=False, allow_nan=False).encode())
            if digest != metadata["model_manifest_sha256"]:
                raise ValueError("Inner manifest differs from model link.")
        return metadata, model
    except (KeyError, TypeError) as exc:
        raise ValueError("Incomplete model metadata.") from exc


def read_prediction_csv(path, metadata):
    path = Path(path)
    if path.suffix.lower() != ".csv":
        raise ValueError("Use an uncompressed CSV.")
    with path.open("rb") as stream:
        content = stream.read(10 * 1024 * 1024 + 1)
    if len(content) > 10 * 1024 * 1024:
        raise ValueError("Prediction CSV exceeds 10 MiB.")
    text = content.decode("utf-8-sig")
    if "\x00" in text:
        raise ValueError("CSV contains null characters.")
    reader = csv.reader(io.StringIO(text, newline=""), strict=True)
    header = next(reader, [])
    expected = metadata["feature_columns"]
    if len(header) != len(set(header)) or set(header) != set(expected):
        raise ValueError("CSV must contain exactly the saved feature columns, without the target.")
    rows = []
    for row in reader:
        if len(row) != len(header) or len(rows) >= 100_000:
            raise ValueError("Malformed row or row limit exceeded.")
        rows.append(row)
    if not rows:
        raise ValueError("Prediction CSV has no data rows.")
    X = pd.DataFrame(rows, columns=header).replace("", np.nan)
    for col in metadata["numeric_columns"]:
        X[col] = pd.to_numeric(X[col], errors="raise").astype(float)
        if np.isinf(X[col]).any():
            raise ValueError("Numeric features cannot contain infinity.")
    return X.loc[:, expected], _digest(content)


def _predict_worker(sender, model, metadata, X):
    try:
        with tempfile.TemporaryDirectory() as tmp:
            store = LocalModelStore(tmp)
            store._path(metadata["model_id"]).write_bytes(model)
            pipeline = store.load_trusted(
                metadata["model_id"], expected_manifest_sha256=metadata["model_manifest_sha256"])
            if list(pipeline.feature_names_in_) != metadata["feature_columns"]:
                raise ValueError("Fitted model columns differ from metadata.")
            values = np.asarray(pipeline.predict(X), dtype=float)
            if values.shape != (len(X),) or not np.isfinite(values).all():
                raise ValueError("Invalid regression predictions.")
            sender.send({"status": "completed", "predictions": values.tolist()})
    except Exception as exc:
        sender.send({"status": "failed", "error_type": type(exc).__name__})
    finally:
        sender.close()


def predict_regression_csv(model_path, csv_path, *, trusted=False, timeout_seconds=60):
    if trusted is not True:
        raise ValueError("Only load your own trusted local model; joblib can execute code.")
    metadata, model = inspect_regression(model_path)
    X, source_hash = read_prediction_csv(csv_path, metadata)
    result = _run(_predict_worker, (model, metadata, X), timeout_seconds)
    return {"schema_version": "1.0", "mode": "csv_regression_predictions",
            "model_id": metadata["model_id"], "model_sha256": metadata["model_sha256"],
            "input_sha256": source_hash, "target_column": metadata["target_column"],
            "row_count": len(X), "predictions": result["predictions"]}
