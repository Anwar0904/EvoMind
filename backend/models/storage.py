import hashlib
import io
import json
import os
import tempfile
from pathlib import Path
from uuid import UUID
from zipfile import ZIP_STORED, ZipFile

import joblib
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from backend.models.environment import current_model_environment


class LocalModelStore:
    """Store immutable artifacts created by trusted local training."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, model_id: str) -> Path:
        if not isinstance(model_id, str):
            raise ValueError("model_id must be a UUID string.")
        try:
            canonical = str(UUID(model_id))
        except ValueError as exc:
            raise ValueError("model_id must be a valid UUID.") from exc
        return self.root / f"{canonical}.zip"

    def save(self, pipeline: Pipeline, *, model_id: str) -> Path:
        """Publish a fitted pipeline without overwriting an artifact."""
        destination = self._path(model_id)
        if not isinstance(pipeline, Pipeline):
            raise ValueError("Expected a scikit-learn Pipeline.")
        check_is_fitted(pipeline)

        buffer = io.BytesIO()
        joblib.dump(pipeline, buffer, compress=3)
        payload = buffer.getvalue()
        manifest = {
            "schema_version": "1.0",
            "model_id": destination.stem,
            "environment": current_model_environment(),
            "pipeline_sha256": hashlib.sha256(payload).hexdigest(),
        }

        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=self.root, prefix=".pending-", delete=False
            ) as temporary:
                temporary_path = Path(temporary.name)
                with ZipFile(temporary, "w", compression=ZIP_STORED) as archive:
                    archive.writestr(
                        "manifest.json",
                        json.dumps(manifest, sort_keys=True, allow_nan=False),
                    )
                    archive.writestr("pipeline.joblib", payload)
                temporary.flush()
                os.fsync(temporary.fileno())
            os.link(temporary_path, destination)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
        return destination

    def _read_verified(self, model_id: str) -> tuple[dict, bytes]:
        path = self._path(model_id)
        with ZipFile(path) as archive:
            names = archive.namelist()
            if sorted(names) != ["manifest.json", "pipeline.joblib"]:
                raise ValueError("Unexpected model artifact contents.")
            manifest = json.loads(archive.read("manifest.json"))
            payload = archive.read("pipeline.joblib")

        required = {
            "schema_version", "model_id", "environment", "pipeline_sha256"
        }
        if not isinstance(manifest, dict) or set(manifest) != required:
            raise ValueError("Invalid model manifest.")
        if manifest["schema_version"] != "1.0":
            raise ValueError("Unsupported model artifact version.")
        if manifest["model_id"] != path.stem:
            raise ValueError("Model identity does not match its filename.")
        if manifest["pipeline_sha256"] != hashlib.sha256(payload).hexdigest():
            raise ValueError("Model payload checksum does not match.")
        return manifest, payload

    def inspect(self, model_id: str) -> dict:
        """Verify integrity and read metadata without loading Python objects."""
        manifest, _ = self._read_verified(model_id)
        return manifest

    def load_trusted(
        self,
        model_id: str,
        *,
        expected_manifest_sha256: str | None = None,
    ) -> Pipeline:
        """Load only artifacts from a trusted source; checks are not authentication."""
        manifest, payload = self._read_verified(model_id)
        if expected_manifest_sha256 is not None:
            canonical = json.dumps(
                manifest,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            )
            actual_hash = hashlib.sha256(
                canonical.encode("utf-8")
            ).hexdigest()
            if actual_hash != expected_manifest_sha256:
                raise ValueError(
                    "Model manifest does not match the verified link."
                )
        if manifest["environment"] != current_model_environment():
            raise ValueError("Model environment does not match this runtime.")
        pipeline = joblib.load(io.BytesIO(payload))
        if not isinstance(pipeline, Pipeline):
            raise ValueError("Artifact does not contain a Pipeline.")
        check_is_fitted(pipeline)
        return pipeline
