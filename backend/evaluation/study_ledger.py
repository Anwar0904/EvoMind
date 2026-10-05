"""Persistent, conservative budget reservations for a finite study.

Reservations are never refunded. Unique batch slots and validated plan
totals bound execution without a shared mutable budget counter.
The guarantee assumes the ledger files are retained and unmodified.
"""
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from uuid import uuid4


def _json(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False,
    )


def _hash(value):
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


def _now():
    return datetime.now(timezone.utc).isoformat()


def _integer(value):
    return type(value) is int and value >= 0


def _read(path):
    def reject_constant(value):
        raise ValueError("Ledger JSON must contain finite values.")
    return json.loads(
        path.read_text(encoding="utf-8"), parse_constant=reject_constant,
    )


def _write_exclusive(path, value):
    content = _json(value) + "\n"
    with path.open("x", encoding="utf-8") as handle:
        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())
    if _read(path) != value:
        raise ValueError("Ledger readback differs.")


def _validate_manifest(manifest):
    if not isinstance(manifest, dict) or manifest.get("schema_version") != "1.0":
        raise ValueError("Invalid study manifest.")
    if set(manifest) != {
        "schema_version", "study_id", "configuration", "batches",
        "total_fit_cap", "total_call_cap",
    }:
        raise ValueError("Unexpected study manifest fields.")
    if not isinstance(manifest["study_id"], str) or not manifest["study_id"].strip():
        raise ValueError("A study identity is required.")
    if not isinstance(manifest["configuration"], dict) or not manifest["configuration"]:
        raise ValueError("Frozen study configuration is required.")
    if not all(_integer(manifest[key]) for key in ("total_fit_cap", "total_call_cap")):
        raise ValueError("Study caps must be nonnegative integers.")
    batches = manifest["batches"]
    if not isinstance(batches, list) or not batches:
        raise ValueError("A finite batch plan is required.")
    keys = []
    for batch in batches:
        if not isinstance(batch, dict) or set(batch) != {"key", "fits", "calls"}:
            raise ValueError("Invalid batch plan.")
        if not isinstance(batch["key"], str) or not batch["key"].strip():
            raise ValueError("A batch identity is required.")
        if not _integer(batch["fits"]) or not _integer(batch["calls"]):
            raise ValueError("Batch caps must be nonnegative integers.")
        keys.append(batch["key"])
    if len(set(keys)) != len(keys):
        raise ValueError("Batch identities must be unique.")
    if sum(batch["fits"] for batch in batches) > manifest["total_fit_cap"]:
        raise ValueError("Planned fits exceed the study cap.")
    if sum(batch["calls"] for batch in batches) > manifest["total_call_cap"]:
        raise ValueError("Planned calls exceed the study cap.")
    _json(manifest)


class StudyLedger:
    def __init__(self, root):
        self.root = Path(root)
        manifest = _read(self.root / "manifest.json")
        _validate_manifest(manifest)
        self._manifest = deepcopy(manifest)
        self._manifest_hash = _hash(manifest)

    @classmethod
    def create(cls, root, manifest):
        snapshot = deepcopy(manifest)
        _validate_manifest(snapshot)
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
        _write_exclusive(root / "manifest.json", snapshot)
        return cls(root)

    @property
    def manifest(self):
        return deepcopy(self._manifest)

    def _check_manifest(self):
        current = _read(self.root / "manifest.json")
        _validate_manifest(current)
        if _hash(current) != self._manifest_hash:
            raise ValueError("Study manifest changed.")

    def _batch(self, key):
        if not isinstance(key, str):
            raise ValueError("Invalid batch identity.")
        selected = [b for b in self._manifest["batches"] if b["key"] == key]
        if len(selected) != 1:
            raise ValueError("Batch is outside the frozen study plan.")
        return selected[0]

    def _path(self, key, suffix):
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
        return self.root / f"{digest}.{suffix}.json"

    def check_available(self, key):
        self._check_manifest()
        self._batch(key)
        if self._path(key, "outcome").exists():
            raise ValueError("Batch outcome already exists.")
        if self._path(key, "reservation").exists():
            raise FileExistsError("Batch reservation already exists.")

    def reserve(self, key):
        self._check_manifest()
        batch = self._batch(key)
        reservation = {
            "schema_version": "1.0",
            "manifest_sha256": self._manifest_hash,
            "batch": deepcopy(batch),
            "reservation_id": str(uuid4()),
            "started_at": _now(),
            "accounting": "full_batch_caps_permanently_reserved",
        }
        # A previously written outcome without its claim is inconsistent.
        if self._path(key, "outcome").exists():
            raise ValueError("Batch outcome already exists.")
        _write_exclusive(self._path(key, "reservation"), reservation)
        return deepcopy(reservation)

    def record_outcome(
        self, reservation, *, status, actual_fits=None,
        actual_calls=None, evidence=None,
    ):
        self._check_manifest()
        if status not in {"completed", "failed", "inconclusive"}:
            raise ValueError("Invalid batch outcome status.")
        if not isinstance(reservation, dict):
            raise ValueError("Invalid reservation.")
        batch = reservation.get("batch")
        if not isinstance(batch, dict):
            raise ValueError("Invalid reservation batch.")
        planned = self._batch(batch.get("key"))
        saved = _read(self._path(planned["key"], "reservation"))
        if (
            saved != reservation
            or saved.get("manifest_sha256") != self._manifest_hash
            or batch != planned
        ):
            raise ValueError("Reservation differs from its saved claim.")
        for value, cap in (
            (actual_fits, planned["fits"]),
            (actual_calls, planned["calls"]),
        ):
            if value is not None and (not _integer(value) or value > cap):
                raise ValueError("Actual resource count exceeds its reservation.")
        if status == "completed" and (
            actual_fits is None or actual_calls is None
        ):
            raise ValueError("Completed batches require actual resource counts.")
        if evidence is not None and not isinstance(evidence, dict):
            raise ValueError("Outcome evidence must be an object.")
        outcome = {
            "schema_version": "1.0",
            "reservation_sha256": _hash(saved),
            "batch_key": planned["key"],
            "status": status,
            "finished_at": _now(),
            "actual_fits": actual_fits,
            "actual_calls": actual_calls,
            "evidence": deepcopy(evidence or {}),
            "reserved_fits": planned["fits"],
            "reserved_calls": planned["calls"],
        }
        _write_exclusive(self._path(planned["key"], "outcome"), outcome)
        return deepcopy(outcome)
