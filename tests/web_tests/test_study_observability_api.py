import json
import uuid

import pytest

from backend.core.config import settings
from backend.services.study_observability import get_llm_guidance_study_observability
from test_research_configurations import client, register_and_login
from test_study_observability import study_evidence  # noqa: F401


URL = "/api/v1/research/llm-guidance-study/observability"


@pytest.fixture(scope="module")
def study_cookies():
    register_and_login(f"study-api-{uuid.uuid4()}@example.com")
    cookies = dict(client.cookies)
    client.cookies.clear()
    return cookies


@pytest.fixture(autouse=True)
def authenticate(study_cookies):
    client.cookies.clear()
    client.cookies.update(study_cookies)
    yield
    client.cookies.clear()


def test_requires_authentication(study_evidence, monkeypatch):
    from backend.api.routes import research

    def unexpected():
        pytest.fail("Authentication must precede study artifact access.")

    monkeypatch.setattr(research, "get_llm_guidance_study_observability", unexpected)
    client.cookies.clear()
    assert client.get(URL).status_code == 401


def test_valid_evidence_is_project_independent_and_safe(study_evidence):
    root, _, _, _ = study_evidence
    before = {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}
    response = client.get(URL)
    assert response.status_code == 200, response.text
    assert response.json() == get_llm_guidance_study_observability()
    assert response.json()["cases"][0]["winner_llm_ancestor_proposal_ids"]
    for excluded in ("prompt", "response", "api_key", "PRIVATE_", str(root), "outcome_evidence"):
        assert excluded not in response.text
    assert client.get(URL).json() == response.json()
    assert {path: path.read_bytes() for path in root.rglob("*") if path.is_file()} == before


def test_missing_evidence_is_404(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "llm_guidance_study_root", str(tmp_path / "missing"))
    response = client.get(URL)
    assert response.status_code == 404
    assert response.json() == {"detail": "LLM guidance study evidence is not available."}


def test_invalid_evidence_is_500_without_details(study_evidence):
    root, _, _, _ = study_evidence
    (root / "manifest.json").write_text('{"api_key":"PRIVATE_CREDENTIAL"}')
    response = client.get(URL)
    assert response.status_code == 500
    assert response.json() == {"detail": "Stored LLM guidance study evidence is invalid or inconsistent."}
    assert "PRIVATE_" not in response.text
    assert str(root) not in response.text


def test_query_cannot_select_an_arbitrary_study_root(study_evidence, tmp_path):
    alternate = tmp_path / "alternate"
    alternate.mkdir()
    (alternate / "manifest.json").write_text(json.dumps({"invalid": True}))
    response = client.get(URL, params={"ledger_root": str(alternate)})
    assert response.status_code == 200
    assert response.json()["study_id"] == "web-study-fixture"
