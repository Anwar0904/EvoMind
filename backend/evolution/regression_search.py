"""Bounded regression search: family coverage, measured selection, mutation."""
from backend.ml.selection_metrics import resolve_metric, metric_direction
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
from backend.ml.selection_metrics import regression_rank_key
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


def _run_csv_regression_search(path, *, target_column, numeric_columns,
                              strategy="mutation_only", max_evaluations=12,
                              timeout_seconds=30, search_timeout_seconds=180,
                              test_fraction=0.2, validation_fraction=0.2,
                              test_seed=42, validation_seed=17, sampling_seed=17,
                              llm_client=None, max_llm_calls=1, max_call_seconds=60,
                              checkpoint=None, pause_after_evaluations=None, provider_identity=None,
                              selection_metric="rmse"):
    selection_metric = resolve_metric("regression", selection_metric)
    if strategy not in ("random", "mutation_only", "llm_guided"):
        raise ValueError("Unknown regression strategy.")
    if strategy == "llm_guided":
        if not callable(getattr(llm_client, "generate", None)):
            raise ValueError("LLM-guided regression requires a provider client.")
    elif llm_client is not None:
        raise ValueError("A provider client requires llm_guided.")
    if type(max_llm_calls) is not int or not 1 <= max_llm_calls <= 10:
        raise ValueError("LLM call cap must be from 1 to 10.")
    if type(max_evaluations) is not int or not 1 <= max_evaluations <= 1000:
        raise ValueError("Fit cap must be an integer from 1 to 1000.")
    if type(sampling_seed) is not int or not 0 <= sampling_seed < 2**32:
        raise ValueError("Sampling seed must be an unsigned 32-bit integer.")
    for value in (timeout_seconds, search_timeout_seconds, max_call_seconds):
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
    llm_attempts = []
    model_calls = 0
    from backend.evolution.regression_checkpoint import validate_state, tuple_state, digest
    controls = {"selection_metric": selection_metric, "max_evaluations": max_evaluations, "timeout_seconds": timeout_seconds,
                "search_timeout_seconds": search_timeout_seconds, "sampling_seed": sampling_seed,
                "test_seed": test_seed, "validation_seed": validation_seed,
                "test_fraction": test_fraction, "validation_fraction": validation_fraction,
                "max_llm_calls": max_llm_calls, "max_call_seconds": max_call_seconds}
    config = {"strategy": strategy, "controls": controls,
              "provider_identity_sha256": digest(provider_identity)}
    elapsed_base, finished = 0., None
    if checkpoint is not None:
        saved = checkpoint.start(config, provenance, grid)
        if saved is not None:
            if not isinstance(saved, dict) or saved.get("reference_count") != len(GRIDS):
                raise ValueError("Checkpoint reference families differ.")
            validate_state(saved, grid, max_evaluations, max_llm_calls)
            attempts, history = saved["attempts"], saved["history"]
            pending, remaining = saved["pending"], saved["remaining"]
            llm_attempts, model_calls = saved["llm_attempts"], saved["model_calls"]
            rng.setstate(tuple_state(saved["rng_state"]))
            elapsed_base, finished = saved["elapsed_seconds"], saved["finished"]
            active = saved["inflight"]
            if active is not None:
                if active["kind"] == "fit":
                    attempts.append({"pipeline": active["pipeline"], "status": "failed",
                                     "error_type": "InterruptedFit"})
                    history.append({"evaluation": len(attempts), "operator": active["operator"],
                                    "parent": active["parent"], "candidate": active["pipeline"],
                                    "status": "failed"})
                else:
                    # A reserved attempt is spent, but entry into generate is unknown.
                    llm_attempts.append({"status": "failed", "error_type": "InterruptedGuidance",
                                         "model_calls": 0, "call_count_unknown": True,
                                         "after_evaluations": len(attempts),
                                         "available_count": active["available_count"]})
            seen = {_key(a["pipeline"]) for a in attempts}
    started = monotonic()
    deadline = started + max(0., search_timeout_seconds - elapsed_base)
    initial_fits = len(attempts)

    def save(inflight=None, reserve=0., terminal=None):
        if checkpoint is not None:
            checkpoint.save({
                "attempts": attempts, "history": history, "pending": pending, "remaining": remaining,
                "rng_state": rng.getstate(), "llm_attempts": llm_attempts, "model_calls": model_calls,
                "reference_count": len(GRIDS), "inflight": inflight, "finished": terminal,
                # Before dispatch, reserve the full allowed operation time. If killed,
                # resume charges that reservation, never grants a fresh time budget.
                "elapsed_seconds": elapsed_base + monotonic() - started + reserve})
    save(terminal=finished)
    stop = "search_space_exhausted"
    while len(attempts) < max_evaluations:
        if finished is not None:
            stop = finished
            break
        if pause_after_evaluations is not None and len(attempts) - initial_fits >= pause_after_evaluations:
            stop = "paused"
            break
        if monotonic() >= deadline:
            stop = "search_timeout"
            break
        if not pending:
            available = [s for s in remaining if _key(s) not in seen]
            if not available:
                break
            ranked = sorted((a for a in attempts if a["status"] == "completed"),
                            key=lambda a: regression_rank_key(a, selection_metric))
            if strategy == "llm_guided" and ranked and len(llm_attempts) < max_llm_calls:
                from backend.ai.regression_guidance import select_candidate
                call_budget = min(max_call_seconds, deadline - monotonic())
                if call_budget <= 0:
                    stop = "search_timeout"
                    break
                save({"kind": "guidance", "available_count": len(available)}, reserve=call_budget)
                guidance = select_candidate(llm_client, available, ranked, call_budget,
                                            selection_metric=selection_metric)
                model_calls += guidance["model_calls"]
                record = {**guidance, "after_evaluations": len(attempts),
                          "available_count": len(available)}
                if guidance["status"] == "accepted":
                    child = available[guidance["candidate_index"]]
                    record["candidate"] = deepcopy(child)
                    pending.append((child, "llm_selection", None))
                llm_attempts.append(record)
                save()
            if not pending and strategy in ("mutation_only", "llm_guided") and ranked:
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
        budget = min(timeout_seconds, deadline - monotonic())
        if budget <= 0:
            pending.insert(0, (spec, operator, parent))
            stop = "search_timeout"
            break
        save({"kind": "fit", "pipeline": spec, "operator": operator, "parent": parent}, reserve=budget)
        seen.add(_key(spec))
        outcome = _evaluate(spec, data, numeric_columns, budget)
        attempts.append({"pipeline": deepcopy(spec), **outcome})
        history.append({"evaluation": len(attempts), "operator": operator,
                        "parent": deepcopy(parent), "candidate": deepcopy(spec),
                        "status": outcome["status"]})
        save()
    else:
        stop = "max_evaluations"
    save(terminal=None if stop == "paused" else stop)
    ranked = sorted((a for a in attempts if a["status"] == "completed"),
                    key=lambda a: regression_rank_key(a, selection_metric))
    report = {
        "schema_version": "1.0", "task_type": "regression",
        "mode": "bounded_csv_regression_search", "strategy": strategy,
        "status": "paused" if stop == "paused" else ("completed" if ranked else "failed"),
        "selection_metric": selection_metric, "selection_direction": metric_direction(selection_metric),
        "actual_fit_evaluations": len(attempts), "actual_model_calls": model_calls,
        "llm_attempts": llm_attempts,
        "uncertain_model_call_attempts": sum(bool(c.get("call_count_unknown")) for c in llm_attempts),
        "llm_guidance_mode": "measured_feedback_pool_selection" if strategy == "llm_guided" else None,
        "reserved_test_evaluation": "not_performed", "promotion_allowed": False,
        "data_provenance": provenance,
        "controls": controls,
        "search_space": {"name": GRID_NAME, "family_names": list(GRIDS),
                         "candidate_count": len(grid)},
        "result": {"best_pipeline": deepcopy(ranked[0]["pipeline"]) if ranked else None,
                   "ranked": ranked, "attempts": attempts, "history": history,
                   "stop_reason": stop},
    }
    json.dumps(report, allow_nan=False)
    return report


def run_csv_regression_search(path, *, checkpoint_path=None, resume=False,
                              pause_after_evaluations=None, provider_identity=None, **kwargs):
    """Resume an unchanged local run, retaining all original lifetime budgets."""
    from backend.evolution.regression_checkpoint import checkpoint_session
    if pause_after_evaluations is not None:
        if (type(pause_after_evaluations) is not int or pause_after_evaluations < 1
                or checkpoint_path is None):
            raise ValueError("Pause requires a checkpoint and a positive integer fit count.")
    if checkpoint_path is not None and kwargs.get("strategy") == "llm_guided":
        if not isinstance(provider_identity, dict) or not provider_identity:
            raise ValueError("Guided checkpointing requires a stable, non-secret provider identity.")
    with checkpoint_session(checkpoint_path, resume) as checkpoint:
        return _run_csv_regression_search(
            path, checkpoint=checkpoint, pause_after_evaluations=pause_after_evaluations,
            provider_identity=provider_identity, **kwargs)
