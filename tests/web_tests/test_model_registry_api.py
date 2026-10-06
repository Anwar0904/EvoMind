import json
import uuid
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select

from backend.core.config import settings
from backend.core.security import create_access_token
from backend.database.dependencies import get_db
from backend.main import app
from backend.models import EvolutionRun, Project, RegisteredModel, User
from backend.schemas.model_registry import RegisteredModelResponse
from test_model_registry_persistence import (  # noqa: F401
    registered_model_factory, registry_db,
)
from test_model_registry_service import (  # noqa: F401
    registry_evidence, registry_stores,
)


def base(project_id):
    return f"/api/v1/projects/{project_id}/model-registry"


def register(client, context):
    return client.post(base(context.project_id) + "/register", json={"evolution_run_id": str(context.run_id)})


@pytest.fixture
def api_client(registry_db, monkeypatch):
    db, references = registry_db

    def isolated_db():
        yield db

    # Keep real cookie/JWT authentication and user lookup. Only the connection is
    # overridden so API commits stay inside the fixture's rollback transaction.
    monkeypatch.setitem(app.dependency_overrides, get_db, isolated_db)
    with TestClient(app) as client:
        client.cookies.set(settings.auth_cookie_name, create_access_token(references.user_id))
        yield client


@pytest.fixture
def other_projects(registry_db):
    db, references = registry_db
    owned = Project(owner_id=references.user_id, name="Other owned project")
    foreign_user = User(email=f"registry-foreign-{uuid.uuid4()}@example.com", password_hash="fixture-only")
    db.add_all([owned, foreign_user])
    db.flush()
    foreign = Project(owner_id=foreign_user.id, name="Foreign project")
    db.add(foreign)
    db.commit()
    return SimpleNamespace(owned_id=owned.id, foreign_id=foreign.id, foreign_user_id=foreign_user.id)


OPERATIONS = [("GET", ""), ("POST", "/register"), ("GET", "/{id}"), ("POST", "/{id}/retire")]


@pytest.mark.parametrize("method,suffix", OPERATIONS)
def test_all_operations_require_authentication(api_client, registry_db, method, suffix):
    _, references = registry_db
    api_client.cookies.clear()
    response = api_client.request(method, base(references.project_id) + suffix.format(id=uuid.uuid4()), json={"evolution_run_id": str(uuid.uuid4())} if suffix == "/register" else None)
    assert response.status_code == 401


@pytest.mark.parametrize("method,suffix", OPERATIONS)
def test_foreign_projects_are_hidden_before_registration(api_client, other_projects, monkeypatch, method, suffix):
    from backend.api.routes import model_registry

    def unexpected(*args, **kwargs):
        pytest.fail("Ownership must be checked before registration or artifact access.")

    monkeypatch.setattr(model_registry, "register_verified_model", unexpected)
    response = api_client.request(method, base(other_projects.foreign_id) + suffix.format(id=uuid.uuid4()), json={"evolution_run_id": str(uuid.uuid4())} if suffix == "/register" else None)
    assert response.status_code == 404
    assert response.json() == {"detail": "Project not found."}


def test_empty_registry_is_200(api_client, registry_db):
    _, references = registry_db
    response = api_client.get(base(references.project_id))
    assert response.status_code == 200
    assert response.json() == []


def test_missing_project_and_run_are_404(api_client, registry_db):
    _, references = registry_db
    assert api_client.get(base(uuid.uuid4())).status_code == 404
    response = api_client.post(base(references.project_id) + "/register", json={"evolution_run_id": str(uuid.uuid4())})
    assert response.status_code == 404
    assert response.json() == {"detail": "Evolution run not found."}


@pytest.mark.parametrize("status", ["queued", "running", "failed"])
def test_incomplete_runs_return_409(api_client, registry_evidence, status):
    context = registry_evidence
    context.db.get(EvolutionRun, context.run_id).status = status
    context.db.commit()
    response = register(api_client, context)
    assert response.status_code == 409
    assert "completed evolution run" in response.json()["detail"]


@pytest.mark.parametrize("piece", ["link", "search", "final", "model"])
def test_missing_final_model_evidence_returns_409(api_client, registry_evidence, piece):
    context = registry_evidence
    path = context.model_path if piece == "model" else getattr(context.stores, f"{piece}_store").root / f"{context.search_id}.json"
    path.unlink()
    before = {file: file.read_bytes() for file in context.root.rglob("*") if file.is_file()}
    response = register(api_client, context)
    assert response.status_code == 409
    assert response.json() == {"detail": "Verified final-model evidence is not available for this evolution run."}
    assert api_client.get(base(context.project_id)).json() == []
    assert {file: file.read_bytes() for file in context.root.rglob("*") if file.is_file()} == before


def test_verified_registration_retry_list_and_detail_match(api_client, registry_evidence):
    context = registry_evidence
    response = register(api_client, context)
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["model_id"] == context.link["model_id"]
    assert body["evolution_run_id"] == str(context.run_id)
    assert body["validation_metrics"] == context.search["result"]["survivors"][0]["metrics"]
    assert body["final_test_metrics"] == context.final["report"]["test_metrics"]
    assert body["validation_metrics"] != body["final_test_metrics"]
    assert set(body) == set(RegisteredModelResponse.model_fields)
    saved = context.db.get(RegisteredModel, uuid.UUID(body["id"]))
    assert RegisteredModelResponse.model_validate(saved).model_dump(mode="json") == body
    repeated = register(api_client, context)
    assert repeated.status_code == 201
    assert repeated.json() == body
    assert api_client.get(base(context.project_id)).json() == [body]
    detail = api_client.get(base(context.project_id) + f'/{body["id"]}')
    assert detail.status_code == 200
    assert detail.json() == body
    assert context.db.scalar(select(func.count()).select_from(RegisteredModel).where(RegisteredModel.evolution_run_id == context.run_id)) == 1
    for forbidden in ("artifact_path", "stored_path", "pipeline.joblib", "manifest.json", str(context.root), "environment"):
        assert forbidden not in response.text
        assert forbidden not in detail.text


def test_user_b_cannot_enumerate_or_retire_user_a_model(api_client, registry_evidence, other_projects):
    context = registry_evidence
    registered = register(api_client, context).json()
    model_id = registered["id"]
    api_client.cookies.clear()
    api_client.cookies.set(settings.auth_cookie_name, create_access_token(other_projects.foreign_user_id))
    for method, suffix in (("GET", f"/{model_id}"), ("POST", f"/{model_id}/retire")):
        response = api_client.request(method, base(context.project_id) + suffix)
        assert response.status_code == 404
        assert response.json() == {"detail": "Project not found."}
        # Even under B's own project, A's registered resource is hidden.
        assert api_client.request(method, base(other_projects.foreign_id) + suffix).status_code == 404
    assert register(api_client, context).status_code == 404
    assert context.db.get(RegisteredModel, uuid.UUID(model_id)).status == "registered"


def test_owned_other_project_cannot_read_retire_or_register_foreign_resource(api_client, registry_evidence, other_projects):
    context = registry_evidence
    model_id = register(api_client, context).json()["id"]
    assert api_client.get(base(other_projects.owned_id) + f"/{model_id}").status_code == 404
    assert api_client.post(base(other_projects.owned_id) + f"/{model_id}/retire").status_code == 404
    assert api_client.post(base(other_projects.owned_id) + "/register", json={"evolution_run_id": str(context.run_id)}).status_code == 404
    assert api_client.get(base(other_projects.owned_id)).json() == []


@pytest.mark.parametrize("suffix", ["/{id}", "/{id}/retire"])
def test_missing_model_is_404(api_client, registry_db, suffix):
    _, references = registry_db
    method = "POST" if suffix.endswith("retire") else "GET"
    response = api_client.request(method, base(references.project_id) + suffix.format(id=uuid.uuid4()))
    assert response.status_code == 404
    assert response.json() == {"detail": "Registered model not found."}


def test_retirement_is_idempotent_preserves_evidence_and_remains_listed(api_client, registry_evidence):
    context = registry_evidence
    original = register(api_client, context).json()
    url = base(context.project_id) + f'/{original["id"]}/retire'
    before = {file: file.read_bytes() for file in context.root.rglob("*") if file.is_file()}
    response = api_client.post(url)
    assert response.status_code == 200
    retired = response.json()
    assert retired["status"] == "retired"
    assert datetime.fromisoformat(retired["retired_at"].replace("Z", "+00:00")).utcoffset() is not None
    for field in original.keys() - {"status", "retired_at", "updated_at"}:
        assert retired[field] == original[field]
    assert api_client.post(url).json() == retired
    assert api_client.get(base(context.project_id)).json() == [retired]
    assert api_client.get(base(context.project_id) + f'/{original["id"]}').json() == retired
    repeated = register(api_client, context)
    assert repeated.status_code == 201
    assert repeated.json() == retired
    assert {file: file.read_bytes() for file in context.root.rglob("*") if file.is_file()} == before


@pytest.mark.parametrize("piece", ["link", "final", "model"])
def test_tampered_evidence_returns_500_without_paths(api_client, registry_evidence, piece):
    context = registry_evidence
    if piece == "model":
        context.model_path.write_bytes(b"invalid archive")
    else:
        path = getattr(context.stores, f"{piece}_store").root / f"{context.search_id}.json"
        changed = json.loads(path.read_text())
        if piece == "link":
            changed["source_search_sha256"] = "0" * 64
        else:
            changed["report"]["test_metrics"]["accuracy"] = 0.123
        path.write_text(json.dumps(changed))
    response = register(api_client, context)
    assert response.status_code == 500
    assert response.json() == {"detail": "Persisted model evidence failed research-contract verification."}
    assert str(context.root) not in response.text
    assert "pipeline.joblib" not in response.text
    assert api_client.get(base(context.project_id)).json() == []


def test_registration_api_never_executes_or_publishes_models(api_client, registry_evidence):
    context = registry_evidence
    before = {file: file.read_bytes() for file in context.root.rglob("*") if file.is_file()}
    with patch("backend.models.storage.joblib.load") as load, \
         patch("backend.ml.training.train_classification_pipeline") as train, \
         patch("backend.evaluation.final.evaluate_final_classification_with_model") as evaluate, \
         patch("backend.models.storage.LocalModelStore.load_trusted") as trusted, \
         patch("backend.models.storage.LocalModelStore.save") as publish:
        response = register(api_client, context)
        assert response.status_code == 201, response.text
    for dangerous in (load, train, evaluate, trusted, publish):
        dangerous.assert_not_called()
    assert {file: file.read_bytes() for file in context.root.rglob("*") if file.is_file()} == before


def test_registry_list_is_scoped_and_newest_first(api_client, registry_db, registered_model_factory, other_projects):
    db, references = registry_db
    older = registered_model_factory(created_at=datetime(2000, 1, 1, tzinfo=timezone.utc))
    db.add(older)
    db.commit()
    newer = registered_model_factory(created_at=datetime(2001, 1, 1, tzinfo=timezone.utc))
    db.add(newer)
    db.commit()
    other = registered_model_factory(project_id=other_projects.owned_id)
    db.add(other)
    db.commit()
    response = api_client.get(base(references.project_id))
    assert response.status_code == 200
    assert [entry["id"] for entry in response.json()] == [str(newer.id), str(older.id)]


@pytest.mark.parametrize("body", [{}, {"evolution_run_id": "invalid"}])
def test_registration_requires_a_valid_run_uuid(api_client, registry_db, body):
    _, references = registry_db
    assert api_client.post(base(references.project_id) + "/register", json=body).status_code == 422
