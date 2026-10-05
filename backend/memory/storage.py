import json
import os
import tempfile
from pathlib import Path
from uuid import UUID


class LocalMemoryStore:
    """Publish immutable local JSON memory records."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _record_path(self, record_id: str) -> Path:
        if not isinstance(record_id, str):
            raise ValueError("record_id must be a UUID string.")
        try:
            canonical_id = str(UUID(record_id))
        except ValueError as exc:
            raise ValueError("record_id must be a valid UUID.") from exc
        return self.root / f"{canonical_id}.json"

    def save(self, record: dict) -> Path:
        """Publish a complete record without replacing an existing ID."""
        if not isinstance(record, dict):
            raise ValueError("Memory record must be a dictionary.")

        destination = self._record_path(record.get("record_id"))
        content = json.dumps(
            record,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        ) + "\n"

        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.root,
                prefix=".pending-",
                suffix=".json",
                delete=False,
            ) as temporary:
                temporary_path = Path(temporary.name)
                temporary.write(content)
                temporary.flush()
                os.fsync(temporary.fileno())

            os.link(temporary_path, destination)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

        return destination

    def load(self, record_id: str) -> dict:
        """Read a finite JSON record whose identity matches its filename."""
        path = self._record_path(record_id)
        record = json.loads(path.read_text(encoding="utf-8"))
        if (
            not isinstance(record, dict)
            or self._record_path(record.get("record_id")) != path
        ):
            raise ValueError("Stored memory identity does not match its filename.")

        json.dumps(record, allow_nan=False)
        return record
