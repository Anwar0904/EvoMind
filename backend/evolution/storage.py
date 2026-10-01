import json
import os
import tempfile
from pathlib import Path
from uuid import UUID


class LocalSearchStore:
    """Store immutable search JSON records for local development."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _record_path(self, search_id: str) -> Path:
        if not isinstance(search_id, str):
            raise ValueError("search_id must be a UUID string.")
        try:
            canonical_id = str(UUID(search_id))
        except ValueError as exc:
            raise ValueError("search_id must be a valid UUID.") from exc
        return self.root / f"{canonical_id}.json"

    def save(self, record: dict) -> Path:
        """Publish a complete JSON record without replacing an existing ID."""
        if not isinstance(record, dict):
            raise ValueError("Search record must be a dictionary.")

        destination = self._record_path(record.get("search_id"))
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

    def load(self, search_id: str) -> dict:
        """Read a stored record and check its identity."""
        path = self._record_path(search_id)
        record = json.loads(path.read_text(encoding="utf-8"))
        if (
            not isinstance(record, dict)
            or self._record_path(record.get("search_id")) != path
        ):
            raise ValueError("Stored search identity does not match its filename.")
        return record
