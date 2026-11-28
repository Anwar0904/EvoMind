"""Atomic local JSON checkpoints. Checksums detect corruption, not forgery."""
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

from backend.evolution.environment import current_search_environment

LIMIT = 16 * 1024 * 1024


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def implementation():
    root = Path(__file__).resolve().parents[2]
    paths = (
        "backend/evolution/regression_checkpoint.py",
        "backend/evolution/regression_search.py", "backend/ml/selection_metrics.py",
        "backend/data/regression_csv.py",
        "backend/ml/regression.py",
        "backend/ai/regression_guidance.py",
        "backend/ai/factory.py", "backend/ai/ollama.py",
        "backend/ai/openai_client.py", "backend/ai/anthropic_client.py",
        "backend/ai/hosted_common.py",
    )
    return {p: hashlib.sha256((root / p).read_bytes()).hexdigest() for p in paths}


@contextmanager
def checkpoint_session(path, resume):
    if type(resume) is not bool:
        raise ValueError("Resume must be boolean.")
    if path is None:
        if resume:
            raise ValueError("Resume requires a checkpoint path.")
        yield None
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # OS advisory locks release on process exit, including a crash. Keep the
    # lock file: unlinking it would let another writer lock a different inode.
    with path.with_name(path.name + ".lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            if os.fstat(lock.fileno()).st_size == 0:
                lock.write(b"0")
                lock.flush()
            lock.seek(0)
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise ValueError("Checkpoint is in use by another search.") from exc
        else:
            import fcntl
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise ValueError("Checkpoint is in use by another search.") from exc
        try:
            if path.exists() != resume:
                raise ValueError("Resume requires an existing checkpoint; a new search requires a new path.")
            yield Checkpoint(path, resume)
        finally:
            if os.name == "nt":
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(lock, fcntl.LOCK_UN)


class Checkpoint:
    def __init__(self, path, resume):
        self.path, self.resume = path, resume
        self.identity = None

    def start(self, config, provenance, grid):
        self.identity = {
            "config": config, "data_provenance": provenance, "grid": grid,
            "environment": current_search_environment(),
            "implementation_sha256": implementation(),
        }
        if not self.resume:
            return None
        try:
            with self.path.open("rb") as stream:
                raw = stream.read(LIMIT + 1)
            if len(raw) > LIMIT:
                raise ValueError("Checkpoint exceeds size limit.")
            envelope = json.loads(raw)
            payload = envelope["payload"]
            if (envelope["sha256"] != digest(payload)
                    or payload["version"] != 1
                    or payload["mode"] != "csv_regression_checkpoint"
                    or canonical(payload["identity"]) != canonical(self.identity)):
                raise ValueError("Checkpoint checksum, source, controls, grid, code or environment differs.")
            return payload["state"]
        except (KeyError, TypeError, json.JSONDecodeError) as exc:
            raise ValueError("Malformed regression checkpoint.") from exc

    def save(self, state):
        payload = {"version": 1, "mode": "csv_regression_checkpoint",
                   "identity": self.identity, "state": state}
        raw = (canonical({"sha256": digest(payload), "payload": payload}) + "\n").encode()
        if len(raw) > LIMIT:
            raise ValueError("Checkpoint exceeds size limit.")
        fd, name = tempfile.mkstemp(prefix="." + self.path.name + "-", dir=self.path.parent)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(name, self.path)
            if os.name != "nt":
                directory = os.open(self.path.parent, os.O_RDONLY)
                try:
                    os.fsync(directory)
                finally:
                    os.close(directory)
        finally:
            if os.path.exists(name):
                os.unlink(name)


def validate_state(state, grid, cap, call_cap):
    """Validate continuation invariants before fitting or provider calls."""
    try:
        if not isinstance(state, dict):
            raise ValueError("Checkpoint state must be an object.")
        keys = {canonical(s) for s in grid}
        attempts, history = state["attempts"], state["history"]
        pending, remaining = state["pending"], state["remaining"]
        calls = state["llm_attempts"]
        if (not all(isinstance(v, list) for v in (attempts, history, pending, remaining, calls))
                or len(attempts) != len(history) or len(attempts) > cap or len(calls) > call_cap):
            raise ValueError("Invalid checkpoint accounting.")
        seen = set()
        for index, (a, h) in enumerate(zip(attempts, history), 1):
            key = canonical(a["pipeline"])
            if key not in keys or key in seen or a["status"] not in ("completed", "failed"):
                raise ValueError("Invalid checkpoint candidate.")
            seen.add(key)
            if (h["evaluation"] != index or h["candidate"] != a["pipeline"]
                    or h["status"] != a["status"]):
                raise ValueError("Checkpoint history differs from attempts.")
            if a["status"] == "completed":
                m = a["metrics"]
                if (set(m) != {"rmse", "mae", "r2"}
                        or any(type(v) not in (int, float) or not math.isfinite(v) for v in m.values())
                        or m["rmse"] < 0 or m["mae"] < 0 or m["r2"] > 1):
                    raise ValueError("Invalid checkpoint metrics.")
        queued = set()
        for spec, operator, parent in pending:
            key = canonical(spec)
            if (key not in keys or key in seen or key in queued
                    or operator not in ("reference", "mutation", "exploration", "random", "llm_selection")
                    or (parent is not None and canonical(parent) not in seen)):
                raise ValueError("Invalid checkpoint queue.")
            queued.add(key)
        if ({canonical(s) for s in remaining} != {canonical(s) for s in grid[state["reference_count"]:]}
                or len(remaining) != len(grid) - state["reference_count"]):
            raise ValueError("Invalid exploration order.")
        for c in calls:
            if (c["status"] not in ("accepted", "failed") or type(c["model_calls"]) is not int
                    or c["model_calls"] not in (0, 1)
                    or type(c["after_evaluations"]) is not int
                    or not 0 <= c["after_evaluations"] <= len(attempts)):
                raise ValueError("Invalid provider accounting.")
            if c["status"] == "accepted" and canonical(c["candidate"]) not in keys:
                raise ValueError("Invalid selected candidate.")
        if state["model_calls"] != sum(c["model_calls"] for c in calls):
            raise ValueError("Provider call total differs.")
        elapsed = state["elapsed_seconds"]
        if type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError("Invalid elapsed search time.")
        active = state["inflight"]
        if active is not None:
            if active["kind"] == "fit":
                if (len(attempts) >= cap or canonical(active["pipeline"]) not in keys
                        or canonical(active["pipeline"]) in seen | queued):
                    raise ValueError("Invalid in-flight fit.")
            elif active["kind"] == "guidance":
                if len(calls) >= call_cap:
                    raise ValueError("Invalid in-flight guidance.")
            else:
                raise ValueError("Invalid in-flight operation.")
        if state["finished"] is not None and (state["finished"] not in (
                "max_evaluations", "search_timeout", "search_space_exhausted") or active is not None):
            raise ValueError("Invalid completion marker.")
        import random
        probe = random.Random()
        probe.setstate(tuple_state(state["rng_state"]))
    except (KeyError, TypeError, IndexError, OverflowError) as exc:
        raise ValueError("Malformed regression continuation state.") from exc


def tuple_state(value):
    return tuple(tuple_state(x) for x in value) if isinstance(value, list) else value
