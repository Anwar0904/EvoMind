import json
import os
import re
import tempfile
from pathlib import Path
from uuid import UUID

from backend.evolution.checkpoints import (
    checkpoint_identity,
    validate_search_checkpoint,
)


class LocalCheckpointStore:
    """Publish validated generation checkpoints without overwriting."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, search_id: str, generation: int) -> Path:
        checkpoint_identity(search_id, generation)
        canonical_id = str(UUID(search_id))
        return (
            self.root
            / canonical_id
            / f"generation-{generation:06d}.json"
        )

    def save(self, record: dict) -> Path:
        validate_search_checkpoint(record)
        destination = self._path(
            record["search_id"],
            record["state"]["completed_generations"],
        )
        content = json.dumps(
            record,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        ) + "\n"
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = None

        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=destination.parent,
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

    def load(self, search_id: str, generation: int) -> dict:
        path = self._path(search_id, generation)
        record = json.loads(path.read_text(encoding="utf-8"))
        validate_search_checkpoint(record)
        if (
            record["search_id"] != str(UUID(search_id))
            or record["state"]["completed_generations"] != generation
        ):
            raise ValueError("Checkpoint identity does not match its path.")
        return record

    def latest(self, search_id: str) -> dict:
        directory = self._path(search_id, 1).parent
        generations = []
        for path in directory.glob("generation-*.json"):
            match = re.fullmatch(r"generation-(\d{6,})\.json", path.name)
            if match is None:
                continue
            generation = int(match.group(1))
            if generation > 0 and path == self._path(search_id, generation):
                generations.append(generation)

        if not generations:
            raise FileNotFoundError("No completed checkpoint exists.")
        return self.load(search_id, max(generations))
