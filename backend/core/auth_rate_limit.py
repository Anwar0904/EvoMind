"""Atomic, persistent authentication limits for one host with a local volume.

SQLite serializes writers across API processes on the same filesystem. This
is not a distributed limiter: replicas on separate hosts require an edge limit.
Never trust caller-supplied Forwarded/X-Forwarded-For here.
"""
import hashlib
import sqlite3
import time
from pathlib import Path

from fastapi import HTTPException, Request
from backend.core.config import settings


def consume_attempt(path: str, key: str, limit: int, window: int, *, now: float | None = None) -> int:
    """Return retry delay, or zero when admitted. Fail closed on store errors."""
    current = int(time.time() if now is None else now)
    bucket = current // window
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path, timeout=5, isolation_level=None) as connection:
        connection.execute("BEGIN IMMEDIATE")
        connection.execute("CREATE TABLE IF NOT EXISTS attempts (key TEXT PRIMARY KEY, bucket INTEGER NOT NULL, count INTEGER NOT NULL)")
        connection.execute("DELETE FROM attempts WHERE bucket < ?", (bucket,))
        row = connection.execute("SELECT count FROM attempts WHERE key = ? AND bucket = ?", (key, bucket)).fetchone()
        if row and row[0] >= limit:
            connection.commit()
            return (bucket + 1) * window - current
        connection.execute("INSERT INTO attempts VALUES (?, ?, 1) ON CONFLICT(key) DO UPDATE SET count = count + 1", (key, bucket))
        connection.commit()
    return 0


def require_auth_capacity(request: Request) -> None:
    operation = request.url.path.rsplit("/", 1)[-1]
    limit = settings.auth_login_limit if operation == "login" else settings.auth_register_limit
    peer = request.client.host if request.client else "unknown"
    key = hashlib.sha256(f"{operation}:{peer}".encode()).hexdigest()
    try:
        retry = consume_attempt(settings.auth_rate_limit_path, key, limit, settings.auth_rate_window_seconds)
    except (sqlite3.Error, OSError) as exc:
        raise HTTPException(503, "Sign in is temporarily unavailable") from exc
    if retry:
        raise HTTPException(429, "Too many attempts. Try again shortly.", headers={"Retry-After": str(retry)})
