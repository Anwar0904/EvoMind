"""Spawned fit-and-score worker with local cleanup and an orphan watchdog."""
import math
import multiprocessing as mp
import os
import threading
import time
import warnings

from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import f1_score


def _watchdog(deadline, done, parent):
    while not done.wait(.1):
        if time.monotonic() >= deadline or (parent is not None and not parent.is_alive()):
            os._exit(124)


def _child(sender, template, X_train, y_train, X_valid, y_valid, deadline):
    done = threading.Event()
    parent = mp.parent_process()
    if time.monotonic() >= deadline or (parent is not None and not parent.is_alive()):
        sender.close()
        return
    threading.Thread(target=_watchdog, args=(deadline, done, parent), daemon=True).start()
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fitted = clone(template).fit(X_train, y_train)
            score = float(f1_score(y_valid, fitted.predict(X_valid), average="macro", zero_division=0))
        sender.send(dict(status="completed", score=score,
                         converged=not any(issubclass(w.category, ConvergenceWarning) for w in caught),
                         warning_categories=sorted({w.category.__name__ for w in caught})[:10]))
    except Exception as error:
        sender.send(dict(status="failed", error_type=type(error).__name__))
    finally:
        done.set()
        sender.close()


def evaluate_fold(template, X_train, y_train, X_valid, y_valid, *, timeout_seconds):
    if type(timeout_seconds) not in (int, float) or not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("Invalid fold timeout")
    context = mp.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    deadline = time.monotonic() + timeout_seconds
    process = context.Process(target=_child,
                              args=(sender, template, X_train, y_train, X_valid, y_valid, deadline),
                              daemon=True)
    try:
        process.start()
        sender.close()
        if not receiver.poll(max(0, deadline - time.monotonic())):
            return {"status": "timed_out", "error_type": "FoldTimeout"}
        try:
            message = receiver.recv()
        except EOFError:
            return dict(status="timed_out", error_type="FoldTimeout") if time.monotonic() >= deadline else dict(status="failed", error_type="FoldWorkerExited")
        if time.monotonic() >= deadline:
            return {"status": "timed_out", "error_type": "FoldTimeout"}
        if message.get("status") == "completed":
            score = message.get("score")
            if type(score) not in (int, float) or not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError("Invalid fold score")
            if type(message.get("converged")) is not bool:
                raise ValueError("Invalid convergence result")
        return message
    finally:
        if process.pid is not None:
            process.join(.1)
            if process.is_alive():
                process.terminate()
                process.join(2)
            if process.is_alive():
                process.kill()
                process.join(2)
            if process.is_alive():
                raise RuntimeError("Fold worker cleanup failed")
            process.close()
        receiver.close()
        sender.close()
