"""One reserved-test attempt per source/target/holdout in a local receipt store."""
from backend.ml.selection_metrics import resolve_metric, metric_direction
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
import platform
from importlib.metadata import version
from pathlib import Path

from backend.data.regression_csv import _prepare_regression_frame
from backend.evolution.regression_search import _evaluate
from backend.ml.selection_metrics import regression_rank_key
from backend.ml.regression import GRIDS, GRID_NAME, candidates, validate_regression_pipeline


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _hash(value):
    return hashlib.sha256(_json(value).encode()).hexdigest()


def _metrics(metrics):
    if not isinstance(metrics, dict) or set(metrics) != {"rmse", "mae", "r2"}:
        raise ValueError("Invalid regression metrics.")
    for name, value in metrics.items():
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError("Metrics must be finite numbers.")
        if name != "r2" and value < 0:
            raise ValueError("Errors cannot be negative.")
    if metrics["r2"] > 1:
        raise ValueError("R-squared cannot exceed one.")


def _validate(report):
    """Check winner/ranking/accounting consistency; hashes are not signatures."""
    try:
        report = json.loads(_json(report))
        metric = resolve_metric("regression", report["selection_metric"])
        if report["selection_metric"] != metric:
            raise ValueError("Invalid recorded selection metric.")
        if report["controls"].get("selection_metric", "rmse") != metric:
            raise ValueError("Selection metric differs from search controls.")
        if (report["schema_version"] != "1.0"
                or report["mode"] != "bounded_csv_regression_search"
                or report["task_type"] != "regression"
                or report["status"] != "completed"
                or report["strategy"] not in ("random", "mutation_only", "llm_guided")
                or report["selection_direction"] != metric_direction(metric)
                or report["reserved_test_evaluation"] != "not_performed"
                or report["promotion_allowed"] is not False):
            raise ValueError("Require a completed, unevaluated regression search.")
        if report["search_space"] != {
            "name": GRID_NAME, "family_names": list(GRIDS), "candidate_count": len(candidates())
        }:
            raise ValueError("Regression grid differs.")
        result = report["result"]
        attempts = result["attempts"]
        fits, cap = report["actual_fit_evaluations"], report["controls"]["max_evaluations"]
        if (type(fits) is not int or type(cap) is not int or not 1 <= fits <= cap <= 1000
                or not isinstance(attempts, list) or len(attempts) != fits):
            raise ValueError("Inconsistent fit accounting.")
        seen, completed = set(), []
        for attempt in attempts:
            spec = attempt["pipeline"]
            if not validate_regression_pipeline(spec) or _json(spec) in seen:
                raise ValueError("Invalid or duplicate candidate.")
            seen.add(_json(spec))
            if attempt["status"] == "completed":
                _metrics(attempt["metrics"])
                completed.append(attempt)
            elif attempt["status"] != "failed":
                raise ValueError("Invalid attempt status.")
        ranked = sorted(completed, key=lambda a: regression_rank_key(a, metric))
        if not ranked or result["ranked"] != ranked or result["best_pipeline"] != ranked[0]["pipeline"]:
            raise ValueError("Winner must match the development ranking.")
        provenance, controls = report["data_provenance"], report["controls"]
        partition = provenance["partition"]
        if partition["test_used_for_search"] is not False or partition["method"] != "random_holdout":
            raise ValueError("Require an unused random holdout.")
        for key in ("test_seed", "validation_seed", "test_fraction", "validation_fraction"):
            if controls[key] != partition[key]:
                raise ValueError("Split controls differ.")
        return report
    except (KeyError, TypeError, IndexError, OverflowError) as exc:
        raise ValueError("Incomplete regression search report.") from exc


def evaluate_regression_final(csv_path, search_report, *, output_dir, timeout_seconds=60):
    """Refit the frozen winner on train+validation; score the reserved test once.

    The exclusive receipt is claimed BEFORE worker startup. Failed or interrupted
    attempts also consume the local holdout claim. Keep this store across runs.
    """
    if type(timeout_seconds) not in (int, float) or not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("Timeout must be positive and finite.")
    report = _validate(search_report)
    p = report["data_provenance"]
    frame, y, cats, actual = _prepare_regression_frame(
        csv_path, target_column=p["target_column"], numeric_columns=p["numeric_columns"],
        **{key: report["controls"][key] for key in (
            "test_seed", "validation_seed", "test_fraction", "validation_fraction")})
    if _json(actual) != _json(p):
        raise ValueError("CSV contents, feature selection or recorded partitions differ.")
    parts = actual["partition"]
    dev = parts["train_indices"] + parts["validation_indices"]
    test = parts["reserved_test_indices"]
    if y.iloc[test].nunique() < 2:
        raise ValueError("Reserved test target is constant; R-squared is undefined.")
    spec = deepcopy(report["result"]["best_pipeline"])
    # Independent of winner, search strategy, feature choices and validation seed.
    # A different search on the same holdout must not silently score it again.
    holdout_id = _hash({"source_sha256": p["source_sha256"], "target": p["target_column"],
                        "test_indices": sorted(test)})
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    receipt_path = destination / (holdout_id + ".json")
    receipt = {
        "schema_version": "1.0", "mode": "csv_regression_final_evaluation",
        "task_type": "regression", "status": "started",
        "source_search_sha256": _hash(report), "holdout_id": holdout_id,
        "pipeline": spec, "data_provenance": actual,
        "development_rows": len(dev), "test_rows": len(test),
        "selection_metric": "validation_" + report["selection_metric"], "test_used_for_selection": False,
        "promotion_allowed": False, "model_exported": False,
        "timeout_seconds": timeout_seconds, "actual_model_calls": 0,
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "environment": {"python": platform.python_version(),
                        "packages": {name: version(name) for name in ("numpy", "pandas", "scikit-learn")}},
        "implementation_sha256": {
            name: hashlib.sha256((Path(__file__).resolve().parents[2] / name).read_bytes()).hexdigest()
            for name in ("backend/evaluation/regression_final.py", "backend/data/regression_csv.py",
                         "backend/evolution/regression_search.py", "backend/ml/regression.py")},

    }
    try:
        stream = receipt_path.open("x")
    except FileExistsError as exc:
        raise ValueError("This holdout already has a final-attempt receipt; no fit started.") from exc
    with stream:
        stream.write(_json(receipt) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    # If the interpreter is killed, the started receipt remains and blocks reuse.
    try:
        outcome = _evaluate(spec, (frame.iloc[dev], y.iloc[dev], frame.iloc[test],
                                  y.iloc[test], cats), p["numeric_columns"], timeout_seconds)
        if outcome.get("status") != "completed":
            receipt.update(status="failed", error_type=str(outcome.get("error_type", "WorkerFailed")))
        else:
            _metrics(outcome["metrics"])
            receipt.update(status="completed", test_metrics=outcome["metrics"],
                           warning_categories=outcome.get("warning_categories", []))
    except Exception as exc:
        receipt.update(status="failed", error_type=type(exc).__name__)
    # Atomic replacement leaves the original started receipt intact on failure.
    temporary = receipt_path.with_suffix(".pending")
    with temporary.open("x") as stream:
        stream.write(_json(receipt) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, receipt_path)
    if json.loads(receipt_path.read_text()) != receipt:
        raise RuntimeError("Final receipt readback mismatch.")
    return receipt, receipt_path
