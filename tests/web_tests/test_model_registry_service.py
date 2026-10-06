import json
import uuid
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import pandas as pd
import pytest
from sklearn.datasets import make_classification
from sqlalchemy import func, select, update

from backend.core.config import Settings, settings
from backend.evaluation.final import evaluate_final_classification_with_model
from backend.evaluation.records import build_final_evaluation_record, save_final_evaluation_record
from backend.evaluation.test_partition import reserve_classification_test_set
from backend.evolution.lineage import pipeline_id
from backend.evolution.records import build_search_record, save_search_record
from backend.evolution.storage import LocalSearchStore
from backend.models import DatasetVersion, EvaluationProtocol, EvolutionRun, Project, RegisteredModel
from backend.models.records import build_model_link, save_model_link, validate_model_link
from backend.models.storage import LocalModelStore
from backend.services import model_registry
from backend.services.model_registry import (
    ModelRegistrationInvalid, ModelRegistrationUnavailable,
    configured_model_registry_stores, get_registered_model_for_project,
    get_registered_model_for_run, register_verified_model,
)
from test_model_registry_persistence import registry_db  # noqa: F401


@pytest.fixture(autouse=True)
def registry_stores(tmp_path, monkeypatch):
    for field, directory in (
        ("evolution_search_storage_path", "searches"),
        ("final_evaluation_storage_path", "finals"),
        ("model_artifact_storage_path", "models"),
        ("model_link_storage_path", "links"),
    ):
        monkeypatch.setattr(settings, field, str(tmp_path / directory))
    return configured_model_registry_stores()


@pytest.fixture
def registry_evidence(registry_db, registry_stores, tmp_path):
    db, references = registry_db
    run = EvolutionRun(
        project_id=references.project_id, dataset_version_id=references.dataset_version_id,
        pipeline_version_id=references.pipeline_version_id,
        evaluation_protocol_id=references.evaluation_protocol_id,
        configuration={"random_seed": 42}, random_seed=42, status="completed",
    )
    db.add(run)
    db.commit()
    specification = json.loads((Path(__file__).resolve().parents[2] / "contracts/examples/pipeline.v1.json").read_text())
    winner = {
        "pipeline": deepcopy(specification), "metrics": {"accuracy": 0.65, "f1_macro": 0.63},
        "converged": True, "warnings": [],
    }
    result = {
        "best_pipeline": deepcopy(specification), "survivors": [deepcopy(winner)],
        "history": [{
            "generation": 1, "parents": [deepcopy(specification)], "llm_attempts": [],
            "new_evaluations": 1, "total_evaluations": 1,
            "population": {"ranked": [deepcopy(winner)], "failures": []},
            "survivors": [deepcopy(winner)],
        }],
        "total_evaluations": 1, "stop_reason": "max_generations", "duration_seconds": 0.5,
    }
    search = build_search_record(
        result, search_id=str(run.search_id), dataset_version_id=str(run.dataset_version_id),
        evaluation_protocol_id=str(run.evaluation_protocol_id), configuration={"random_seed": 42},
    )
    save_search_record(search, registry_stores.search_store)

    # Genuine reserved-test fitting occurs only while constructing temporary
    # research evidence, before the registration service is ever invoked.
    values, labels = make_classification(n_samples=80, n_features=4, n_informative=3, n_redundant=0, random_state=7)
    X = pd.DataFrame(values, columns=["a", "b", "c", "d"])
    partition = reserve_classification_test_set(X, pd.Series(labels), test_fraction=0.25, random_seed=42)
    report, fitted = evaluate_final_classification_with_model(
        specification, partition, numeric_columns=list(X.columns), categorical_columns=[],
    )
    final = build_final_evaluation_record(report, search, test_protocol_id="reserved-test-v1")
    save_final_evaluation_record(final, search_store=registry_stores.search_store, final_store=registry_stores.final_store)
    model_id = str(uuid.uuid4())
    model_path = registry_stores.model_store.save(fitted, model_id=model_id)
    sources = {
        "model_store": registry_stores.model_store, "search_store": registry_stores.search_store,
        "final_store": registry_stores.final_store,
    }
    link = build_model_link(model_id, str(run.search_id), **sources)
    save_model_link(link, link_store=registry_stores.link_store, **sources)
    return SimpleNamespace(
        db=db, references=references, stores=registry_stores, root=tmp_path,
        project_id=run.project_id, run_id=run.id, search_id=str(run.search_id),
        search=search, final=final, link=link, model_path=model_path,
    )


def register(context, **kwargs):
    return register_verified_model(
        context.db, project_id=context.project_id, evolution_run_id=context.run_id,
        stores=context.stores, **kwargs,
    )


def row_count(context):
    return context.db.scalar(select(func.count()).select_from(RegisteredModel).where(RegisteredModel.project_id == context.project_id))


def write_record(store, search_id, record):
    # Deliberate corruption/replacement is restricted to this test's temporary stores.
    (store.root / f"{search_id}.json").write_text(json.dumps(record), encoding="utf-8")


def test_registration_exactly_projects_verified_artifacts(registry_evidence):
    context = registry_evidence
    saved = register(context)
    saved_id = saved.id
    context.db.expunge_all()
    saved = context.db.get(RegisteredModel, saved_id)
    assert saved.project_id == context.project_id
    assert saved.dataset_version_id == context.references.dataset_version_id
    assert saved.evolution_run_id == context.run_id
    assert saved.search_id == uuid.UUID(context.search_id)
    assert saved.model_id == uuid.UUID(context.link["model_id"])
    assert saved.schema_version == context.link["schema_version"] == "1.0"
    assert saved.status == "registered"
    assert saved.pipeline_id == pipeline_id(context.search["result"]["best_pipeline"])
    for field in ("pipeline_sha256", "model_manifest_sha256", "source_search_sha256", "source_final_sha256"):
        assert getattr(saved, field) == context.link[field]
    assert saved.validation_metrics == context.search["result"]["survivors"][0]["metrics"]
    assert saved.final_test_metrics == context.final["report"]["test_metrics"]
    assert saved.validation_metrics != saved.final_test_metrics
    assert saved.pipeline_id != saved.pipeline_sha256
    assert saved.test_protocol_id == context.final["test_protocol_id"]
    assert saved.model_link_created_at == datetime.fromisoformat(context.link["created_at"].replace("Z", "+00:00"))
    assert saved.final_evaluation_created_at == datetime.fromisoformat(context.final["created_at"].replace("Z", "+00:00"))
    assert row_count(context) == 1


def test_registration_is_idempotent_and_does_not_revive_retired_rows(registry_evidence):
    context = registry_evidence
    first = register(context)
    registered_id, created_at = first.id, first.created_at
    assert register(context).id == registered_id
    first.status = "retired"
    first.retired_at = datetime.now(timezone.utc)
    context.db.commit()
    retired_at = first.retired_at
    repeated = register(context)
    assert repeated.id == registered_id
    assert repeated.created_at == created_at
    assert repeated.status == "retired" and repeated.retired_at == retired_at
    assert row_count(context) == 1


def test_project_scoped_lookup_helpers(registry_evidence):
    context = registry_evidence
    row = register(context)
    assert get_registered_model_for_project(context.db, registered_model_id=row.id, project_id=context.project_id).id == row.id
    assert get_registered_model_for_run(context.db, evolution_run_id=context.run_id, project_id=context.project_id).id == row.id
    assert get_registered_model_for_project(context.db, registered_model_id=row.id, project_id=uuid.uuid4()) is None
    assert get_registered_model_for_run(context.db, evolution_run_id=context.run_id, project_id=uuid.uuid4()) is None
    assert get_registered_model_for_project(context.db, registered_model_id=uuid.uuid4(), project_id=context.project_id) is None


def test_missing_run_is_not_found_before_reading_evidence(registry_db, monkeypatch):
    db, references = registry_db
    monkeypatch.setattr(LocalSearchStore, "load", lambda *args: pytest.fail("Missing runs must not read research stores."))
    with pytest.raises(LookupError, match="Evolution run not found"):
        register_verified_model(db, project_id=references.project_id, evolution_run_id=uuid.uuid4())


def test_wrong_project_is_not_found_before_reading_evidence(registry_evidence, monkeypatch):
    context = registry_evidence
    monkeypatch.setattr(LocalSearchStore, "load", lambda *args: pytest.fail("Cross-project runs must not read research stores."))
    with pytest.raises(LookupError):
        register_verified_model(context.db, project_id=uuid.uuid4(), evolution_run_id=context.run_id, stores=context.stores)
    assert row_count(context) == 0


@pytest.mark.parametrize("status", ["queued", "running", "failed"])
def test_incomplete_runs_are_unavailable(registry_evidence, monkeypatch, status):
    context = registry_evidence
    context.db.get(EvolutionRun, context.run_id).status = status
    context.db.commit()
    monkeypatch.setattr(LocalSearchStore, "load", lambda *args: pytest.fail("Incomplete runs must not read research stores."))
    with pytest.raises(ModelRegistrationUnavailable, match="completed evolution run"):
        register(context)
    assert row_count(context) == 0


@pytest.mark.parametrize("piece", ["link", "search", "final", "model"])
def test_missing_evidence_does_not_create_or_repair_artifacts(registry_evidence, piece):
    context = registry_evidence
    path = context.model_path if piece == "model" else getattr(context.stores, f"{piece}_store").root / f"{context.search_id}.json"
    path.unlink()
    before = {file: file.read_bytes() for file in context.root.rglob("*") if file.is_file()}
    with pytest.raises(ModelRegistrationUnavailable):
        register(context)
    assert row_count(context) == 0
    assert {file: file.read_bytes() for file in context.root.rglob("*") if file.is_file()} == before


@pytest.mark.parametrize("piece", ["link", "search", "final"])
def test_malformed_json_is_invalid(registry_evidence, piece):
    context = registry_evidence
    (getattr(context.stores, f"{piece}_store").root / f"{context.search_id}.json").write_text("invalid json")
    with pytest.raises(ModelRegistrationInvalid) as error:
        register(context)
    assert str(context.root) not in str(error.value)
    assert row_count(context) == 0


@pytest.mark.parametrize("field", ["pipeline_sha256", "model_manifest_sha256", "source_search_sha256", "source_final_sha256"])
def test_changed_link_hashes_are_invalid(registry_evidence, field):
    context = registry_evidence
    changed = deepcopy(context.link)
    changed[field] = "0" * 64
    write_record(context.stores.link_store, context.search_id, changed)
    with pytest.raises(ModelRegistrationInvalid):
        register(context)
    assert row_count(context) == 0


@pytest.mark.parametrize("piece", ["search", "final", "manifest", "payload", "archive"])
def test_changed_source_artifacts_are_invalid(registry_evidence, piece):
    context = registry_evidence
    if piece == "search":
        changed = deepcopy(context.search)
        changed["result"]["duration_seconds"] += 1
        write_record(context.stores.search_store, context.search_id, changed)
    elif piece == "final":
        changed = deepcopy(context.final)
        changed["report"]["test_metrics"]["accuracy"] = 0.123
        write_record(context.stores.final_store, context.search_id, changed)
    elif piece == "archive":
        context.model_path.write_bytes(b"invalid zip")
    else:
        with ZipFile(context.model_path) as archive:
            manifest = json.loads(archive.read("manifest.json"))
            payload = archive.read("pipeline.joblib")
        if piece == "manifest":
            manifest["environment"]["python"] = "0.0.0"
        else:
            payload += b"changed"
        with ZipFile(context.model_path, "w") as archive:
            archive.writestr("manifest.json", json.dumps(manifest))
            archive.writestr("pipeline.joblib", payload)
    with pytest.raises(ModelRegistrationInvalid):
        register(context)
    assert row_count(context) == 0


@pytest.mark.parametrize("field", ["dataset_version_id", "evaluation_protocol_id"])
def test_research_valid_evidence_must_also_match_run_identity(registry_evidence, field):
    context = registry_evidence
    changed = deepcopy(context.search)
    changed[field] = str(uuid.uuid4())
    write_record(context.stores.search_store, context.search_id, changed)
    final = build_final_evaluation_record(context.final["report"], changed, test_protocol_id="reserved-test-v1")
    write_record(context.stores.final_store, context.search_id, final)
    sources = {"model_store": context.stores.model_store, "search_store": context.stores.search_store, "final_store": context.stores.final_store}
    link = build_model_link(context.link["model_id"], context.search_id, **sources)
    write_record(context.stores.link_store, context.search_id, link)
    validate_model_link(link, **sources)
    with pytest.raises(ModelRegistrationInvalid, match="differs from the evolution run"):
        register(context)
    assert row_count(context) == 0


@pytest.mark.parametrize("piece", ["link", "search", "final"])
def test_wrong_search_identity_is_invalid(registry_evidence, piece):
    context = registry_evidence
    changed = deepcopy(getattr(context, piece))
    changed["search_id"] = str(uuid.uuid4())
    write_record(getattr(context.stores, f"{piece}_store"), context.search_id, changed)
    with pytest.raises(ModelRegistrationInvalid):
        register(context)
    assert row_count(context) == 0


@pytest.mark.parametrize("piece", ["link", "final"])
def test_invalid_evidence_timestamps_are_rejected(registry_evidence, piece):
    context = registry_evidence
    changed = deepcopy(getattr(context, piece))
    changed["created_at"] = "2026-01-01T00:00:00"
    write_record(getattr(context.stores, f"{piece}_store"), context.search_id, changed)
    with pytest.raises(ModelRegistrationInvalid):
        register(context)
    assert row_count(context) == 0


def test_final_pipeline_must_match_search_winner(registry_evidence):
    context = registry_evidence
    changed = deepcopy(context.final)
    changed["selected_pipeline"]["model"]["hyperparameters"]["C"] = 10.0
    write_record(context.stores.final_store, context.search_id, changed)
    with pytest.raises(ModelRegistrationInvalid):
        register(context)
    assert row_count(context) == 0


def test_registration_never_deserializes_trains_evaluates_or_publishes(registry_evidence, monkeypatch):
    context = registry_evidence
    before = {file: file.read_bytes() for file in context.root.rglob("*") if file.is_file()}

    def unexpected(*args, **kwargs):
        pytest.fail("Registration may only verify existing evidence and index it.")

    monkeypatch.setattr(LocalModelStore, "load_trusted", unexpected)
    monkeypatch.setattr(LocalModelStore, "save", unexpected)
    monkeypatch.setattr(LocalSearchStore, "save", unexpected)
    monkeypatch.setattr("backend.evaluation.final.evaluate_final_classification_with_model", unexpected)
    monkeypatch.setattr("backend.ml.training.train_classification_pipeline", unexpected)
    monkeypatch.setattr("backend.ai.ollama.OllamaClient.generate", unexpected)
    with patch("backend.models.storage.joblib.load") as load:
        assert register(context).status == "registered"
        register(context)
    load.assert_not_called()
    assert {file: file.read_bytes() for file in context.root.rglob("*") if file.is_file()} == before


@pytest.mark.parametrize("field", [
    "project_id", "dataset_version_id", "evolution_run_id", "search_id", "model_id",
    "schema_version", "pipeline_id", "pipeline_sha256", "model_manifest_sha256",
    "source_search_sha256", "source_final_sha256", "test_protocol_id",
    "validation_metrics", "final_test_metrics", "model_link_created_at", "final_evaluation_created_at",
])
def test_existing_registry_row_must_match_every_evidence_field(registry_evidence, field):
    context = registry_evidence
    row = register(context)
    row_id = row.id
    if field == "project_id":
        other = Project(owner_id=context.references.user_id, name="Other project")
        context.db.add(other)
        context.db.flush()
        value = other.id
    elif field == "dataset_version_id":
        other = DatasetVersion(dataset_id=context.references.dataset_id, version_number=2, original_filename="fixture.csv", stored_path="fixture-only", sha256="f" * 64, size_bytes=100, row_count=12, column_count=4)
        context.db.add(other)
        context.db.flush()
        value = other.id
    elif field == "evolution_run_id":
        other = EvolutionRun(project_id=context.project_id, dataset_version_id=context.references.dataset_version_id, pipeline_version_id=context.references.pipeline_version_id, evaluation_protocol_id=context.references.evaluation_protocol_id, configuration={}, random_seed=42)
        context.db.add(other)
        context.db.flush()
        value = other.id
    elif field in {"search_id", "model_id"}:
        value = uuid.uuid4()
    elif field.endswith("metrics"):
        value = {"accuracy": 0.02, "f1_macro": 0.01}
    elif field.endswith("created_at"):
        value = datetime(2000, 1, 1, tzinfo=timezone.utc)
    elif field in {"schema_version", "test_protocol_id"}:
        value = "different"
    else:
        value = "0" * 64
    # Bypass ORM synchronization to ensure cached identities cannot hide a
    # mismatch in the persisted registry row from a later registration request.
    context.db.execute(update(RegisteredModel).where(RegisteredModel.id == row_id).values(**{field: value}).execution_options(synchronize_session=False))
    context.db.commit()
    with pytest.raises(ModelRegistrationInvalid, match="Existing registry record differs"):
        register(context)
    assert context.db.scalar(select(func.count()).select_from(RegisteredModel).where(RegisteredModel.id == row_id)) == 1


@pytest.mark.parametrize("field", ["dataset_version_id", "evaluation_protocol_id", "status"])
def test_cached_run_fields_cannot_bypass_persisted_identity_checks(registry_evidence, field):
    context = registry_evidence
    cached = context.db.get(EvolutionRun, context.run_id)
    previous = getattr(cached, field)
    if field == "dataset_version_id":
        other = DatasetVersion(dataset_id=context.references.dataset_id, version_number=2, original_filename="fixture.csv", stored_path="fixture-only", sha256="f" * 64, size_bytes=100, row_count=12, column_count=4)
        context.db.add(other)
        context.db.flush()
        value = other.id
    elif field == "evaluation_protocol_id":
        other = EvaluationProtocol(project_id=context.project_id, dataset_version_id=context.references.dataset_version_id, validation_fraction=0.2)
        context.db.add(other)
        context.db.flush()
        value = other.id
    else:
        value = "running"
    context.db.execute(update(EvolutionRun).where(EvolutionRun.id == context.run_id).values(**{field: value}).execution_options(synchronize_session=False))
    context.db.commit()
    assert getattr(cached, field) == previous
    error = ModelRegistrationUnavailable if field == "status" else ModelRegistrationInvalid
    with pytest.raises(error):
        register(context)
    assert row_count(context) == 0


@pytest.mark.parametrize("mismatch", [False, True])
def test_insert_conflict_reuses_only_strictly_matching_evidence(registry_evidence, monkeypatch, mismatch):
    context = registry_evidence
    original = register(context)
    original_id = original.id
    if mismatch:
        original.source_final_sha256 = "0" * 64
        context.db.commit()
    # Simulate a stale pre-insert lookup; the real PostgreSQL unique constraint
    # exercises rollback and conflict recovery, without timing-dependent threads.
    monkeypatch.setattr(model_registry, "get_registered_model_for_run", lambda *args, **kwargs: None)
    if mismatch:
        with pytest.raises(ModelRegistrationInvalid):
            register(context)
    else:
        assert register(context).id == original_id
    assert row_count(context) == 1


def test_existing_row_does_not_bypass_reverification_of_sources(registry_evidence):
    context = registry_evidence
    row_id = register(context).id
    changed = deepcopy(context.final)
    changed["report"]["test_metrics"]["accuracy"] = 0.123
    write_record(context.stores.final_store, context.search_id, changed)
    with pytest.raises(ModelRegistrationInvalid):
        register(context)
    assert context.db.get(RegisteredModel, row_id).final_test_metrics == context.final["report"]["test_metrics"]
    assert row_count(context) == 1


def test_changed_snapshot_after_research_verification_is_rejected(registry_evidence, monkeypatch):
    context = registry_evidence
    original = model_registry.validate_model_link

    def changed_after_verification(link, **stores):
        original(link, **stores)
        changed = deepcopy(context.final)
        changed["report"]["test_metrics"]["accuracy"] = 0.123
        write_record(context.stores.final_store, context.search_id, changed)

    monkeypatch.setattr(model_registry, "validate_model_link", changed_after_verification)
    with pytest.raises(ModelRegistrationInvalid, match="changed during verification"):
        register(context)
    assert row_count(context) == 0


def test_configured_stores_use_overridden_paths_and_default_registration(registry_evidence):
    context = registry_evidence
    stores = configured_model_registry_stores()
    for field in ("search_store", "final_store", "model_store", "link_store"):
        assert getattr(stores, field).root == getattr(context.stores, field).root
        assert getattr(stores, field).root.is_relative_to(context.root)
    assert register_verified_model(context.db, project_id=context.project_id, evolution_run_id=context.run_id).model_id == uuid.UUID(context.link["model_id"])


def test_store_settings_accept_environment_overrides(tmp_path, monkeypatch):
    for field in ("model_artifact_storage_path", "final_evaluation_storage_path", "model_link_storage_path"):
        monkeypatch.setenv(field.upper(), str(tmp_path / field))
    configured = Settings(database_url="postgresql://fixture", jwt_secret_key="fixture-only", _env_file=None)
    for field in ("model_artifact_storage_path", "final_evaluation_storage_path", "model_link_storage_path"):
        assert getattr(configured, field) == str(tmp_path / field)
