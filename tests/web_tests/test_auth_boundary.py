"""Adversarial HTTP boundary checks; no research logic is altered."""
import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from backend.core.auth_rate_limit import consume_attempt
from backend.core.config import settings
from backend.core.security import create_access_token
from backend.main import app
from backend.models import User, Project
from backend.services.dataset_storage import safe_original_filename, DatasetStorageError
from test_security_hardening import client  # noqa: F401
from test_model_registry_persistence import registry_db  # noqa: F401

PRIVATE_OPERATIONS = [
    (path, method) for path, operations in app.openapi()["paths"].items()
    if path.startswith(("/api/v1/projects", "/api/v1/research"))
    for method in operations if method in {"get", "post", "patch", "delete", "put"}
]


def concrete(path, project=None):
    import re
    return re.sub(r"\{([^}]+)\}", lambda match:
                  str(project) if match[1] == "project_id" and project else
                  "1" if match[1] == "version_number" else str(uuid.uuid4()), path)


@pytest.mark.parametrize("path,method", PRIVATE_OPERATIONS)
def test_every_private_operation_requires_session(client, path, method):
    response = client.request(method, concrete(path), json={})
    assert response.status_code == 401
    assert response.headers["cache-control"] == "no-store"


@pytest.mark.parametrize("path,method", [(p, m) for p, m in PRIVATE_OPERATIONS if "{project_id}" in p and m == "get"])
def test_foreign_project_hidden_for_every_operation(client, registry_db, path, method):
    db, refs = registry_db
    other = User(email=f"boundary-{uuid.uuid4()}@example.com", password_hash="fixture-only")
    db.add(other); db.commit()
    client.cookies.set(settings.auth_cookie_name, create_access_token(other.id))
    response = client.request(method, concrete(path, refs.project_id))
    assert response.status_code == 404


@pytest.mark.parametrize("suffix", ["", "/versions", "/versions/1"])
def test_foreign_dataset_under_owned_project_is_hidden(client, registry_db, suffix):
    db, refs = registry_db
    other = User(email=f"child-boundary-{uuid.uuid4()}@example.com", password_hash="fixture-only")
    db.add(other); db.flush()
    project = Project(owner_id=other.id, name="Other owner's project")
    db.add(project); db.commit()
    client.cookies.set(settings.auth_cookie_name, create_access_token(other.id))
    response = client.get(f"/api/v1/projects/{project.id}/datasets/{refs.dataset_id}{suffix}")
    assert response.status_code == 404


@pytest.mark.parametrize("method", ["POST", "PATCH", "PUT", "DELETE"])
@pytest.mark.parametrize("origin", ["https://evil.example", "null", "http://localhost:3000.evil.example"])
def test_cross_origin_mutations_blocked_even_without_session(method, origin):
    with TestClient(app) as client:
        response = client.request(method, "/api/v1/auth/logout", headers={"Origin": origin})
    assert response.status_code == 403
    assert "access-control-allow-origin" not in response.headers


def test_production_requires_origin_and_accepts_exact_frontend(monkeypatch):
    monkeypatch.setattr(settings, "app_environment", "production")
    with TestClient(app) as client:
        assert client.post("/api/v1/auth/logout").status_code == 403
        assert client.post("/api/v1/auth/logout", headers={"Origin": settings.frontend_origin}).status_code == 204
        assert client.post("/api/v1/auth/logout", headers={"Referer": settings.frontend_origin + "/account"}).status_code == 204
        assert client.post("/api/v1/auth/logout", headers={"Referer": "https://[bad"}).status_code == 403


def test_trusted_host_rejects_foreign_host():
    with TestClient(app) as client:
        response = client.get("/", headers={"Host": "evil.example"})
    assert response.status_code == 400
    assert response.headers["x-frame-options"] == "DENY"


def test_validation_response_does_not_echo_password(client):
    password = "secret"
    response = client.post("/api/v1/auth/login", json={"email": "wrong", "password": password})
    assert response.status_code == 422
    assert password not in response.text
    assert all("input" not in error for error in response.json()["detail"])


def test_secure_cookie_on_login_and_logout(client, monkeypatch):
    monkeypatch.setattr(settings, "cookie_secure", True)
    credentials = {"email": f"secure-{uuid.uuid4()}@example.com", "password": "StrongPassword123!"}
    assert client.post("/api/v1/auth/register", json=credentials).status_code == 201
    for response in (client.post("/api/v1/auth/login", json=credentials), client.post("/api/v1/auth/logout")):
        cookie = response.headers["set-cookie"].lower()
        assert "secure" in cookie and "httponly" in cookie and "samesite=lax" in cookie and "path=/" in cookie


@pytest.mark.parametrize("operation,field", [("login", "auth_login_limit"), ("register", "auth_register_limit")])
def test_auth_endpoints_enforce_limiter(client, monkeypatch, operation, field):
    monkeypatch.setattr(settings, field, 2)
    for _ in range(2):
        assert client.post(f"/api/v1/auth/{operation}", json={}).status_code == 422
    blocked = client.post(f"/api/v1/auth/{operation}", json={})
    assert blocked.status_code == 429
    assert int(blocked.headers["retry-after"]) > 0
    assert blocked.headers["cache-control"] == "no-store"


def test_rate_limit_is_atomic_persistent_and_expires(tmp_path):
    path = str(tmp_path / "attempts.sqlite3")
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: consume_attempt(path, "peer", 5, 60, now=120), range(30)))
    assert results.count(0) == 5
    assert consume_attempt(path, "peer", 5, 60, now=179) == 1
    assert consume_attempt(path, "peer", 5, 60, now=180) == 0
    assert consume_attempt(path, "different-peer", 5, 60, now=180) == 0


def test_rate_limit_fails_closed(client, monkeypatch, tmp_path):
    invalid = tmp_path / "file"; invalid.write_text("not a directory")
    monkeypatch.setattr(settings, "auth_rate_limit_path", str(invalid / "limits.sqlite3"))
    assert client.post("/api/v1/auth/login", json={}).status_code == 503


@pytest.mark.parametrize("filename", ["../../outside.csv", "C:\\private\\outside.csv"])
def test_untrusted_filename_is_metadata_only(filename):
    assert safe_original_filename(filename) == "outside.csv"


def test_filename_control_characters_rejected():
    with pytest.raises(DatasetStorageError): safe_original_filename("bad\nname.csv")


def test_worker_error_is_redacted_at_api_serialization():
    from backend.schemas.experiment import ExperimentErrorResponse
    from backend.schemas.evolution import EvolutionProgressResponse
    assert "secret" not in ExperimentErrorResponse(code="worker", message="/private/path token=secret").model_dump_json()
    validator = EvolutionProgressResponse.safe_error("database password=secret")
    assert "secret" not in validator


def test_production_disables_docs_by_default_and_can_explicitly_enable():
    import subprocess
    import sys
    script = '''
from backend.core.config import settings
settings.app_environment = "production"
settings.api_docs_enabled = DOCS
from backend.main import app
from fastapi.testclient import TestClient
with TestClient(app) as client:
    statuses = [client.get(path).status_code for path in ("/docs", "/redoc", "/openapi.json")]
    assert statuses == EXPECTED, statuses
'''
    for enabled, expected in [(None, [404, 404, 404]), (True, [200, 200, 200])]:
        result = subprocess.run([sys.executable, '-c', script.replace('DOCS', repr(enabled)).replace('EXPECTED', repr(expected))], capture_output=True, text=True)
        assert result.returncode == 0, result.stderr


def test_hsts_only_on_https_production(monkeypatch):
    monkeypatch.setattr(settings, "app_environment", "production")
    with TestClient(app, base_url="https://testserver") as client:
        assert client.get('/').headers['strict-transport-security'] == 'max-age=31536000'
    with TestClient(app, base_url="http://testserver") as client:
        assert 'strict-transport-security' not in client.get('/').headers


def test_internal_exception_body_has_no_secrets(caplog):
    route_count = len(app.routes)
    @app.get('/boundary-error-test')
    def fail():
        raise RuntimeError('password=PRIVATE_SECRET /private/database/path')
    try:
        with TestClient(app, raise_server_exceptions=False) as client:
            response = client.get('/boundary-error-test')
        assert response.status_code == 500
        assert response.json() == {'detail': 'Internal server error'}
        assert response.headers['cache-control'] == 'no-store'
        assert response.headers['referrer-policy'] == 'no-referrer'
        assert 'PRIVATE_SECRET' not in caplog.text
        assert '/private/database/path' not in caplog.text
        assert 'RuntimeError' in caplog.text
    finally:
        del app.router.routes[route_count:]
