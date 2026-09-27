import json
import os
import tempfile
from pathlib import Path
from uuid import UUID


class LocalExperimentStore:
    """Save immutable JSON records for local development."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _record_path(self, experiment_id: str) -> Path:
        if not isinstance(experiment_id, str):
            raise ValueError("experiment_id must be a UUID string.")

        try:
            canonical_id = str(UUID(experiment_id))
        except ValueError as error:
            raise ValueError(
                "experiment_id must be a valid UUID."
            ) from error

        return self.root / f"{canonical_id}.json"

    def save(self, record: dict) -> Path:
        """Publish a complete record without replacing an existing one."""
        if not isinstance(record, dict):
            raise ValueError("Experiment record must be a dictionary.")

        destination = self._record_path(record.get("experiment_id"))

        # Reject unsupported objects and NaN/infinity before writing.
        content = json.dumps(
            record,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        ) + "\n"

        temporary_path = None

        try:
            # Stage the complete file in the destination directory.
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

            # A hard link publishes the completed file and fails if
            # this experiment ID already has a saved record.
            os.link(temporary_path, destination)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

        return destination

    def load(self, experiment_id: str) -> dict:
        """Read a previously saved record."""
        path = self._record_path(experiment_id)
        return json.loads(path.read_text(encoding="utf-8"))