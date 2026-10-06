from __future__ import annotations

import uuid
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
from zipfile import BadZipFile

from sqlalchemy import or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.core.config import settings
from backend.evolution.lineage import pipeline_id
from backend.evolution.storage import LocalSearchStore
from backend.models.records import validate_model_link
from backend.models.registered_model import RegisteredModel
from backend.models.storage import LocalModelStore
from backend.services.evolution_runs import get_evolution_run_for_project


class ModelRegistrationUnavailable(RuntimeError):
    """Required persisted model evidence is unavailable."""


class ModelRegistrationInvalid(RuntimeError):
    """Persisted model evidence is inconsistent."""


@dataclass(frozen=True)
class ModelRegistryStores:
    search_store: LocalSearchStore
    final_store: LocalSearchStore
    model_store: LocalModelStore
    link_store: LocalSearchStore


def configured_model_registry_stores() -> ModelRegistryStores:
    return ModelRegistryStores(
        search_store=LocalSearchStore(settings.evolution_search_storage_path),
        final_store=LocalSearchStore(settings.final_evaluation_storage_path),
        model_store=LocalModelStore(settings.model_artifact_storage_path),
        link_store=LocalSearchStore(settings.model_link_storage_path),
    )


def get_registered_model_for_project(
    db: Session, *, registered_model_id: uuid.UUID, project_id: uuid.UUID,
) -> RegisteredModel | None:
    return db.scalar(select(RegisteredModel).where(
        RegisteredModel.id == registered_model_id,
        RegisteredModel.project_id == project_id,
    ).execution_options(populate_existing=True))


def get_registered_model_for_run(
    db: Session, *, evolution_run_id: uuid.UUID, project_id: uuid.UUID,
) -> RegisteredModel | None:
    return db.scalar(select(RegisteredModel).where(
        RegisteredModel.evolution_run_id == evolution_run_id,
        RegisteredModel.project_id == project_id,
    ).execution_options(populate_existing=True))


def list_registered_models_for_project(db: Session, *, project_id: uuid.UUID) -> list[RegisteredModel]:
    return list(db.scalars(select(RegisteredModel).where(
        RegisteredModel.project_id == project_id,
    ).order_by(RegisteredModel.created_at.desc(), RegisteredModel.id.desc())
        .execution_options(populate_existing=True)))


def retire_registered_model(
    db: Session, *, project_id: uuid.UUID, registered_model_id: uuid.UUID,
) -> RegisteredModel:
    model = get_registered_model_for_project(db, project_id=project_id, registered_model_id=registered_model_id)
    if model is None:
        raise LookupError("Registered model not found.")
    if model.status == "retired":
        return model
    model.status = "retired"
    model.retired_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(model)
    return model


def _parse_timestamp(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (ValueError, AttributeError, TypeError) as exc:
        raise ModelRegistrationInvalid("Recorded model evidence contains an invalid timestamp.") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ModelRegistrationInvalid("Recorded model evidence timestamp must include a timezone.")
    return parsed


def _assert_registry_matches_evidence(existing: RegisteredModel, expected: dict) -> None:
    # Status/retirement and registry timestamps are lifecycle metadata, not source
    # evidence. An idempotent request must preserve them, including retirement.
    for field, value in expected.items():
        if getattr(existing, field) != value:
            raise ModelRegistrationInvalid("Existing registry record differs from verified model evidence.")


def register_verified_model(
    db: Session, *, project_id: uuid.UUID, evolution_run_id: uuid.UUID,
    stores: ModelRegistryStores | None = None,
) -> RegisteredModel:
    """Index verified existing research artifacts without fitting or loading a model."""
    run = get_evolution_run_for_project(db, project_id=project_id, evolution_run_id=evolution_run_id)
    if run is None:
        raise LookupError("Evolution run not found.")
    # Sessions retain identities after commit; verify persisted run fields rather
    # than potentially stale cached status or dataset/protocol references.
    db.refresh(run)
    if run.project_id != project_id:
        raise LookupError("Evolution run not found.")
    if run.status != "completed":
        raise ModelRegistrationUnavailable("Only a completed evolution run can be associated with a registered model.")

    search_id = str(run.search_id)
    try:
        stores = configured_model_registry_stores() if stores is None else stores
        link = stores.link_store.load(search_id)
        search = stores.search_store.load(search_id)
        final = stores.final_store.load(search_id)
        validate_model_link(
            link, model_store=stores.model_store,
            search_store=stores.search_store, final_store=stores.final_store,
        )
        # The research validator reads its own sources. Reject observed changes
        # rather than projecting a different snapshot from the one it verified.
        if (
            stores.link_store.load(search_id) != link
            or stores.search_store.load(search_id) != search
            or stores.final_store.load(search_id) != final
        ):
            raise ModelRegistrationInvalid("Persisted model evidence changed during verification.")

        if link["search_id"] != search_id:
            raise ModelRegistrationInvalid("Model link search identity differs from the evolution run.")
        if search["search_id"] != search_id:
            raise ModelRegistrationInvalid("Stored search identity differs from the evolution run.")
        if search["dataset_version_id"] != str(run.dataset_version_id):
            raise ModelRegistrationInvalid("Stored search dataset version differs from the evolution run.")
        if search["evaluation_protocol_id"] != str(run.evaluation_protocol_id):
            raise ModelRegistrationInvalid("Stored search evaluation protocol differs from the evolution run.")
        if final["dataset_version_id"] != str(run.dataset_version_id):
            raise ModelRegistrationInvalid("Final evaluation dataset version differs from the evolution run.")

        result = search["result"]
        if not isinstance(result.get("survivors"), list) or not result["survivors"]:
            raise ModelRegistrationInvalid("Search has no recorded winning survivor.")
        expected = {
            "project_id": project_id, "dataset_version_id": run.dataset_version_id,
            "evolution_run_id": run.id, "search_id": run.search_id,
            "model_id": uuid.UUID(link["model_id"]), "schema_version": "1.0",
            "pipeline_id": pipeline_id(result["best_pipeline"]),
            "pipeline_sha256": link["pipeline_sha256"],
            "model_manifest_sha256": link["model_manifest_sha256"],
            "source_search_sha256": link["source_search_sha256"],
            "source_final_sha256": link["source_final_sha256"],
            "test_protocol_id": final["test_protocol_id"],
            "validation_metrics": deepcopy(result["survivors"][0]["metrics"]),
            "final_test_metrics": deepcopy(final["report"]["test_metrics"]),
            "model_link_created_at": _parse_timestamp(link["created_at"]),
            "final_evaluation_created_at": _parse_timestamp(final["created_at"]),
        }
    except FileNotFoundError as exc:
        raise ModelRegistrationUnavailable("Verified final-model evidence is not available for this evolution run.") from exc
    except (ValueError, TypeError, KeyError, OSError, BadZipFile) as exc:
        raise ModelRegistrationInvalid("Persisted model evidence failed research-contract verification.") from exc

    existing = get_registered_model_for_run(db, project_id=project_id, evolution_run_id=evolution_run_id)
    if existing is not None:
        _assert_registry_matches_evidence(existing, expected)
        return existing

    registered = RegisteredModel(**expected, status="registered")
    db.add(registered)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        # A concurrent registration can collide on any unique identity. Inspect
        # the conflicting row internally and compare all evidence before reuse;
        # a row belonging to another project/run must never be returned.
        existing = db.scalar(select(RegisteredModel).where(or_(
            RegisteredModel.evolution_run_id == expected["evolution_run_id"],
            RegisteredModel.search_id == expected["search_id"],
            RegisteredModel.model_id == expected["model_id"],
        )).execution_options(populate_existing=True))
        if existing is None:
            raise
        _assert_registry_matches_evidence(existing, expected)
        return existing
    db.refresh(registered)
    return registered
