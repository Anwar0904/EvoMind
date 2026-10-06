import uuid
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from sqlalchemy import delete, inspect
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.database.session import engine
from backend.models import (
    Dataset, DatasetVersion, EvaluationProtocol, EvolutionRun,
    PipelineVersion, Project, RegisteredModel, User,
)


HASH_CONSTRAINTS = {
    "pipeline_id": "ck_registered_models_pipeline_id_length",
    "pipeline_sha256": "ck_registered_models_pipeline_sha256_length",
    "model_manifest_sha256": "ck_registered_models_manifest_sha256_length",
    "source_search_sha256": "ck_registered_models_search_sha256_length",
    "source_final_sha256": "ck_registered_models_final_sha256_length",
}


@pytest.fixture
def registry_db():
    # Real PostgreSQL commits release savepoints, while the outer transaction
    # keeps these database-only fixtures isolated and rolls them all back.
    with engine.connect() as connection:
        transaction = connection.begin()
        with Session(
            bind=connection, join_transaction_mode="create_savepoint",
            expire_on_commit=False, autoflush=False,
        ) as db:
            def persist(row):
                db.add(row)
                db.flush()
                return row.id

            user_id = persist(User(email=f"registry-{uuid.uuid4()}@example.com", password_hash="fixture-only"))
            project_id = persist(Project(owner_id=user_id, name="Registry persistence fixture"))
            dataset_id = persist(Dataset(project_id=project_id, name="Classification fixture"))
            version_id = persist(DatasetVersion(
                dataset_id=dataset_id, version_number=1, original_filename="churn.csv",
                stored_path="fixture-only.csv", sha256="f" * 64,
                size_bytes=100, row_count=12, column_count=4,
            ))
            pipeline_id = persist(PipelineVersion(
                project_id=project_id, dataset_version_id=version_id, specification={"fixture": True},
            ))
            evaluation_id = persist(EvaluationProtocol(
                project_id=project_id, dataset_version_id=version_id, validation_fraction=0.25,
            ))
            db.commit()
            references = SimpleNamespace(
                user_id=user_id, project_id=project_id, dataset_id=dataset_id,
                dataset_version_id=version_id, pipeline_version_id=pipeline_id,
                evaluation_protocol_id=evaluation_id,
            )
            yield db, references
        transaction.rollback()


@pytest.fixture
def registered_model_factory(registry_db):
    db, references = registry_db

    def create(**overrides):
        # No job, model export, or provider request is created for this fixture.
        run = EvolutionRun(
            project_id=references.project_id, dataset_version_id=references.dataset_version_id,
            pipeline_version_id=references.pipeline_version_id,
            evaluation_protocol_id=references.evaluation_protocol_id,
            configuration={"fixture": True}, random_seed=42,
        )
        db.add(run)
        db.commit()
        values = {
            "project_id": references.project_id,
            "dataset_version_id": references.dataset_version_id,
            "evolution_run_id": run.id, "search_id": run.search_id,
            "model_id": uuid.uuid4(),
            "pipeline_id": "a" * 64, "pipeline_sha256": "b" * 64,
            "model_manifest_sha256": "c" * 64, "source_search_sha256": "d" * 64,
            "source_final_sha256": "e" * 64, "test_protocol_id": "reserved-test-v1",
            "validation_metrics": {"accuracy": 0.80, "f1_macro": 0.79},
            "final_test_metrics": {"accuracy": 0.78, "f1_macro": 0.77},
            "model_link_created_at": datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc),
            "final_evaluation_created_at": datetime(2026, 1, 2, 3, 4, 0, tzinfo=timezone.utc),
        }
        return RegisteredModel(**{**values, **overrides})

    return create


def persist(db, entry):
    db.add(entry)
    db.commit()
    db.refresh(entry)
    return entry.id


def reject(db, entry, constraint):
    db.add(entry)
    with pytest.raises(IntegrityError) as error:
        db.commit()
    assert error.value.orig.diag.constraint_name == constraint
    db.rollback()


def test_valid_row_round_trips_identities_metrics_and_timestamps(registry_db, registered_model_factory):
    db, references = registry_db
    entry = registered_model_factory()
    expected = {field: getattr(entry, field) for field in (
        "project_id", "dataset_version_id", "evolution_run_id", "search_id", "model_id",
        *HASH_CONSTRAINTS, "test_protocol_id", "validation_metrics", "final_test_metrics",
        "model_link_created_at", "final_evaluation_created_at",
    )}
    entry_id = persist(db, entry)
    db.expunge_all()
    saved = db.get(RegisteredModel, entry_id)
    assert isinstance(saved.id, uuid.UUID)
    for field, value in expected.items():
        assert getattr(saved, field) == value
    assert saved.project_id == references.project_id
    assert saved.schema_version == "1.0"
    assert saved.status == "registered"
    assert saved.retired_at is None
    assert saved.validation_metrics != saved.final_test_metrics
    assert saved.pipeline_id != saved.pipeline_sha256
    assert saved.created_at.utcoffset() is not None
    assert saved.updated_at.utcoffset() is not None
    assert saved.model_link_created_at.utcoffset() is not None
    assert saved.final_evaluation_created_at.utcoffset() is not None


@pytest.mark.parametrize("status", ["registered", "retired"])
@pytest.mark.parametrize("field", ["search_id", "model_id", "evolution_run_id"])
def test_duplicate_identity_is_rejected_even_after_retirement(
    registry_db, registered_model_factory, field, status,
):
    db, _ = registry_db
    first = registered_model_factory(status=status)
    persist(db, first)
    duplicate = registered_model_factory(**{field: getattr(first, field)})
    reject(db, duplicate, f"uq_registered_models_{field}")


@pytest.mark.parametrize("field", ["project_id", "dataset_version_id", "evolution_run_id"])
def test_foreign_keys_are_enforced(registry_db, registered_model_factory, field):
    db, _ = registry_db
    entry = registered_model_factory(**{field: uuid.uuid4()})
    reject(db, entry, f"registered_models_{field}_fkey")


@pytest.mark.parametrize("field", HASH_CONSTRAINTS)
@pytest.mark.parametrize("length", [0, 63])
def test_provenance_hash_length_is_enforced(registry_db, registered_model_factory, field, length):
    db, _ = registry_db
    entry = registered_model_factory(**{field: "a" * length})
    reject(db, entry, HASH_CONSTRAINTS[field])


@pytest.mark.parametrize("status", ["queued", "promoted", "deployed", ""])
def test_invalid_lifecycle_status_is_rejected(registry_db, registered_model_factory, status):
    db, _ = registry_db
    reject(db, registered_model_factory(status=status), "ck_registered_models_status")


def test_retirement_persists_timestamp_and_preserves_provenance(registry_db, registered_model_factory):
    db, _ = registry_db
    entry = registered_model_factory(updated_at=datetime(2000, 1, 1, tzinfo=timezone.utc))
    entry_id = persist(db, entry)
    provenance = {field: getattr(entry, field) for field in (
        "search_id", "model_id", *HASH_CONSTRAINTS, "validation_metrics", "final_test_metrics",
    )}
    previous_update = entry.updated_at
    retired_at = datetime.now(timezone.utc)
    entry.status = "retired"
    entry.retired_at = retired_at
    db.commit()
    db.expunge_all()
    saved = db.get(RegisteredModel, entry_id)
    assert saved.status == "retired"
    assert saved.retired_at == retired_at
    assert saved.updated_at > previous_update
    for field, value in provenance.items():
        assert getattr(saved, field) == value


def test_evolution_run_deletion_is_restricted(registry_db, registered_model_factory):
    db, _ = registry_db
    entry = registered_model_factory()
    entry_id = persist(db, entry)
    run_id = entry.evolution_run_id
    with pytest.raises(IntegrityError) as error:
        db.execute(delete(EvolutionRun).where(EvolutionRun.id == run_id))
        db.commit()
    assert error.value.orig.diag.constraint_name == "registered_models_evolution_run_id_fkey"
    db.rollback()
    assert db.get(EvolutionRun, run_id) is not None
    assert db.get(RegisteredModel, entry_id) is not None


def test_dataset_version_deletion_is_restricted(registry_db, registered_model_factory):
    db, references = registry_db
    # Isolate the registry FK from existing run/pipeline/protocol restrictions.
    version = DatasetVersion(
        dataset_id=references.dataset_id, version_number=2, original_filename="churn.csv",
        stored_path="fixture-only-v2.csv", sha256="f" * 64,
        size_bytes=100, row_count=12, column_count=4,
    )
    db.add(version)
    db.commit()
    version_id = version.id
    entry_id = persist(db, registered_model_factory(dataset_version_id=version_id))
    with pytest.raises(IntegrityError) as error:
        db.execute(delete(DatasetVersion).where(DatasetVersion.id == version_id))
        db.commit()
    assert error.value.orig.diag.constraint_name == "registered_models_dataset_version_id_fkey"
    db.rollback()
    assert db.get(DatasetVersion, version_id) is not None
    assert db.get(RegisteredModel, entry_id) is not None


def test_project_foreign_key_cascades_registry_deletion(registry_db, registered_model_factory):
    db, references = registry_db
    # Independent FKs are tested in isolation; cross-identity verification is 13B.
    project = Project(owner_id=references.user_id, name="Registry FK isolation")
    db.add(project)
    db.commit()
    project_id = project.id
    entry = registered_model_factory(project_id=project_id)
    entry_id = persist(db, entry)
    run_id = entry.evolution_run_id
    db.execute(delete(Project).where(Project.id == project_id))
    db.commit()
    db.expunge_all()
    assert db.get(RegisteredModel, entry_id) is None
    assert db.get(EvolutionRun, run_id) is not None
    assert db.get(DatasetVersion, references.dataset_version_id) is not None


def test_registry_deletion_preserves_source_database_rows(registry_db, registered_model_factory):
    db, references = registry_db
    entry = registered_model_factory()
    entry_id = persist(db, entry)
    run_id = entry.evolution_run_id
    db.execute(delete(RegisteredModel).where(RegisteredModel.id == entry_id))
    db.commit()
    db.expunge_all()
    assert db.get(RegisteredModel, entry_id) is None
    assert db.get(EvolutionRun, run_id) is not None
    assert db.get(Project, references.project_id) is not None
    assert db.get(DatasetVersion, references.dataset_version_id) is not None


def test_migration_contains_indexes_and_no_artifact_paths(registry_db):
    db, _ = registry_db
    database = inspect(db.connection())
    indexed_fields = {column for index in database.get_indexes("registered_models") for column in index["column_names"]}
    assert {"project_id", "dataset_version_id", "evolution_run_id", "search_id", "model_id", "pipeline_id", "status"} <= indexed_fields
    columns = {column["name"] for column in database.get_columns("registered_models")}
    assert not {"artifact_path", "model_zip_path", "manifest_path", "metrics", "model_binary"} & columns
    assert {"validation_metrics", "final_test_metrics"} <= columns
