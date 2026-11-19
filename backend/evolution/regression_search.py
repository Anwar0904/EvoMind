"""Bounded regression search: family coverage, measured selection, mutation."""
from copy import deepcopy
import json
import math
import multiprocessing as mp
import random
from time import monotonic
import warnings

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from backend.data.regression_csv import prepare_regression_csv
from backend.ml.regression import GRIDS, GRID_NAME, build_regression_pipeline, candidates


def _key(spec):
    return json.dumps(spec, sort_keys=True, allow_nan=False)


def _worker(sender, spec, data, numeric_columns):
    try:
        X, y, Xval, yval, categorical = data
        pipeline = build_regression_pipeline(spec, numeric_columns, categorical)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            pipeline.fit(X, y)
            pred = pipeline.predict(Xval)
        metrics = {"rmse": float(np.sqrt(mean_squared_error(yval, pred))),
                   "mae": float(mean_absolute_error(yval, pred)),
                   "r2": float(r2_score(yval, pred, force_finite=False))}
        if not all(math.isfinite(v) for v in metrics.values()):
            raise ValueError("Nonfinite regression metrics.")
        sender.send({"status": "completed", "metrics": metrics,
                     "warning_categories": sorted({type(w.message).__name__ for w in caught})})
    except Exception as exc:
        sender.send({"status": "failed", "error_type": type(exc).__name__})
    finally:
        sender.close()


def _evaluate(spec, data, numeric_columns, timeout):
    context = mp.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=_worker, args=(sender, spec, data, numeric_columns))
    try:
        process.start()
        sender.close()
        # Drain before join so a worker cannot block on a full pipe.
        if not receiver.poll(timeout):
            return {"status": "failed", "error_type": "TimeoutError"}
        try:
            return receiver.recv()
        except EOFError:
            return {"status": "failed", "error_type": "WorkerExited"}
    finally:
        if process.pid is not None:
            process.join(0.1)
            if process.is_alive():
                process.terminate()
                process.join(2)
            if process.is_alive():
                process.kill()
                process.join()
            process.close()
        receiver.close()
        sender.close()


def _distance(a, b):
    if a["model"]["name"] != b["model"]["name"]:
        return math.inf
    params_a, params_b = a["model"]["hyperparameters"], b["model"]["hyperparameters"]
    return sum(params_a[k] != params_b[k] for k in params_a) + (
        a["preprocessing"] != b["preprocessing"])


def run_csv_regression_search(path, *, target_column, numeric_columns,
                              strategy="mutation_only", max_evaluations=12,
                              timeout_seconds=30, search_timeout_seconds=180,
                              test_fraction=0.2, validation_fraction=0.2,
                              test_seed=42, validation_seed=17, sampling_seed=17):
    if strategy not in ("random", "mutation_only"):
        raise ValueError("Regression currently supports random and mutation_only.")
    if type(max_evaluations) is not int or not 1 <= max_evaluations <= 1000:
        raise ValueError("Fit cap must be an integer from 1 to 1000.")
    if type(sampling_seed) is not int or not 0 <= sampling_seed < 2**32:
        raise ValueError("Sampling seed must be an unsigned 32-bit integer.")
    for value in (timeout_seconds, search_timeout_seconds):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError("Timeouts must be positive finite numbers.")
    prepared = prepare_regression_csv(
        path, target_column=target_column, numeric_columns=numeric_columns,
        test_fraction=test_fraction, validation_fraction=validation_fraction,
        test_seed=test_seed, validation_seed=validation_seed)
    data, provenance = prepared[:5], prepared[5]
    grid = candidates()
    references, remaining = grid[:len(GRIDS)], grid[len(GRIDS):]
    rng = random.Random(sampling_seed)
    rng.shuffle(remaining)
    pending = [(s, "reference", None) for s in references]
    attempts, history, seen = [], [], set()
    deadline = monotonic() + search_timeout_seconds
    stop = "search_space_exhausted"
    while len(attempts) < max_evaluations:
        if monotonic() >= deadline:
            stop = "search_timeout"
            break
        if not pending:
            available = [s for s in remaining if _key(s) not in seen]
            if not available:
                break
            ranked = sorted((a for a in attempts if a["status"] == "completed"),
                            key=lambda a: (a["metrics"]["rmse"], _key(a["pipeline"])))
            if strategy == "mutation_only" and ranked:
                for parent in ranked[:2]:
                    neighbors = [s for s in available if _distance(s, parent["pipeline"]) == 1]
                    rng.shuffle(neighbors)
                    for child in neighbors[:2]:
                        if _key(child) not in {_key(p[0]) for p in pending}:
                            pending.append((child, "mutation", parent["pipeline"]))
            if not pending:
                pending = [(available[0], "random" if strategy == "random" else "exploration", None)]
        spec, operator, parent = pending.pop(0)
        if _key(spec) in seen:
            continue
        seen.add(_key(spec))
        budget = min(timeout_seconds, deadline - monotonic())
        if budget <= 0:
            stop = "search_timeout"
            break
        outcome = _evaluate(spec, data, numeric_columns, budget)
        attempts.append({"pipeline": deepcopy(spec), **outcome})
        history.append({"evaluation": len(attempts), "operator": operator,
                        "parent": deepcopy(parent), "candidate": deepcopy(spec),
                        "status": outcome["status"]})
    else:
        stop = "max_evaluations"
    ranked = sorted((a for a in attempts if a["status"] == "completed"),
                    key=lambda a: (a["metrics"]["rmse"], _key(a["pipeline"])))
    report = {
        "schema_version": "1.0", "task_type": "regression",
        "mode": "bounded_csv_regression_search", "strategy": strategy,
        "status": "completed" if ranked else "failed",
        "selection_metric": "rmse", "selection_direction": "minimize",
        "actual_fit_evaluations": len(attempts), "actual_model_calls": 0,
        "reserved_test_evaluation": "not_performed", "promotion_allowed": False,
        "data_provenance": provenance,
        "controls": {"max_evaluations": max_evaluations, "timeout_seconds": timeout_seconds,
                     "search_timeout_seconds": search_timeout_seconds, "sampling_seed": sampling_seed,
                     "test_seed": test_seed, "validation_seed": validation_seed,
                     "test_fraction": test_fraction, "validation_fraction": validation_fraction},
        "search_space": {"name": GRID_NAME, "family_names": list(GRIDS),
                         "candidate_count": len(grid)},
        "result": {"best_pipeline": deepcopy(ranked[0]["pipeline"]) if ranked else None,
                   "ranked": ranked, "attempts": attempts, "history": history,
                   "stop_reason": stop},
    }
    json.dumps(report, allow_nan=False)
    return report
