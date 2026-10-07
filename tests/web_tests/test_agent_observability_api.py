import json
import uuid
from datetime import datetime, timezone

import pytest
from sqlalchemy import select

from backend.core.config import settings
from backend.database.session import SessionLocal
from backend.evolution.llm_attribution import build_llm_attribution
from backend.evolution.records import load_search_record
from backend.evolution.storage import LocalSearchStore
from backend.integrations import evolution_search
from backend.models.evolution_job import EvolutionJob
from backend.models.evolution_run import EvolutionRun
from backend.schemas.agent_observability import SearchAgentObservabilityResponse
from backend.workers.evolution_worker import process_next_evolution_job
from backend.workers.research_evolution_executor import execute_research_evolution_job
from test_agent_observability import synthetic_guided_record
from test_evolution_api import (  # noqa: F401
    api_context, api_run_factory, authenticate_owner, base,
)
from test_research_configurations import client


def endpoint(project_id, run_id):
    return base(project_id) + f"/{run_id}/agent-observability"


def test_requires_authentication(api_context):
    client.cookies.clear()
    response = client.get(endpoint(api_context["own"][0], uuid.uuid4()))
    assert response.status_code == 401


def test_foreign_project_is_hidden(api_context, api_run_factory):
    run = api_run_factory("foreign")
    response = client.get(endpoint(api_context["foreign"][0], run["id"]))
    assert response.status_code == 404
    assert response.json()["detail"] == "Project not found"


@pytest.mark.parametrize("kind", ["other", "foreign"])
def test_cross_project_run_is_hidden(api_context, api_run_factory, kind):
    run = api_run_factory(kind)
    response = client.get(endpoint(api_context["own"][0], run["id"]))
    assert response.status_code == 404
    assert response.json()["detail"] == "Evolution run not found."


def test_missing_run_returns_404(api_context):
    response = client.get(endpoint(api_context["own"][0], uuid.uuid4()))
    assert response.status_code == 404
    assert response.json()["detail"] == "Evolution run not found."


def test_missing_terminal_search_returns_404(api_context, api_run_factory, evolution_artifacts):
    run = api_run_factory()
    response = client.get(endpoint(api_context["own"][0], run["id"]))
    assert response.status_code == 404
    assert response.json()["detail"] == "Evolution search result is not available."


def test_completed_mutation_only_search_is_truthful_and_read_only(
    api_context, api_run_factory, evolution_artifacts, monkeypatch,
):
    created = api_run_factory()
    run_id = uuid.UUID(created["id"])
    with SessionLocal() as db:
        job = db.scalar(select(EvolutionJob).where(EvolutionJob.evolution_run_id == run_id))
        job.available_at = datetime(1900, 1, 1, tzinfo=timezone.utc)
        db.commit()
    assert process_next_evolution_job(
        worker_id="observability-api-test", executor=execute_research_evolution_job,
    )
    record = load_search_record(created["search_id"], LocalSearchStore(settings.evolution_search_storage_path))
    before = {path: path.read_bytes() for path in evolution_artifacts.rglob("*.json")}

    def unexpected_execution(*args, **kwargs):
        pytest.fail("Observability must never execute research inline.")

    monkeypatch.setattr(evolution_search, "run_population_search", unexpected_execution)
    response = client.get(endpoint(api_context["own"][0], run_id))
    assert response.status_code == 200, response.text
    projection = response.json()
    SearchAgentObservabilityResponse.model_validate(projection)
    assert projection["evolution_run_id"] == created["id"]
    assert projection["search_id"] == created["search_id"]
    assert projection["status"] == "completed"
    assert projection["llm_enabled"] is False
    assert projection["proposals"] == []
    assert projection["provider_telemetry_available"] is False
    assert projection["completed_generations"] == len(record["result"]["history"]) > 0
    assert projection["total_evaluations"] == record["result"]["total_evaluations"] > 0
    assert projection["winner"] == build_llm_attribution(record["result"])["winner"]
    assert projection["winner"]["evaluation_recorded"] is True
    assert projection["winner"]["llm_ancestor_proposal_ids"] == []
    for generation in projection["generations"]:
        for field in ("proposal_attempt_count", "proposed_count", "failed_count", "skipped_duplicate_count", "admitted_count"):
            assert generation[field] == 0
    assert set(projection) == set(SearchAgentObservabilityResponse.model_fields)
    assert client.get(endpoint(api_context["own"][0], run_id)).json() == projection
    assert {path: path.read_bytes() for path in evolution_artifacts.rglob("*.json")} == before
    with SessionLocal() as db:
        run = db.get(EvolutionRun, run_id)
        assert run.status == "completed"
        assert run.total_evaluations == projection["total_evaluations"]


@pytest.mark.parametrize("feedback_format", ["legacy", "compact"])
def test_guided_stored_search_preserves_proposals_and_ancestry(
    api_context, api_run_factory, evolution_artifacts, feedback_format,
):
    created = api_run_factory()
    with SessionLocal() as db:
        run = db.get(EvolutionRun, uuid.UUID(created["id"]))
        record = synthetic_guided_record(db, run, feedback_format=feedback_format)
    response = client.get(endpoint(api_context["own"][0], created["id"]))
    assert response.status_code == 200, response.text
    projection = response.json()
    attribution = build_llm_attribution(record["result"])
    assert projection["llm_enabled"] is True
    assert projection["feedback_format"] == feedback_format
    assert projection["provider_telemetry_available"] is False
    assert projection["proposals"] == attribution["proposals"]
    assert projection["winner"] == attribution["winner"]
    proposal = next(item for item in projection["proposals"] if item["admitted"])
    assert proposal["proposal_status"] == "proposed"
    assert proposal["evaluation_status"] == "completed"
    assert proposal["metrics"] is not None
    assert proposal["pipeline_id"] in projection["winner"]["llm_ancestor_proposal_ids"]
    assert set(projection) == set(SearchAgentObservabilityResponse.model_fields)


@pytest.mark.parametrize("damage", ["schema", "accounting", "dataset_version_id", "evaluation_protocol_id"])
def test_invalid_stored_evidence_returns_500(
    api_context, api_run_factory, evolution_artifacts, damage,
):
    created = api_run_factory()
    with SessionLocal() as db:
        run = db.get(EvolutionRun, uuid.UUID(created["id"]))
        record = synthetic_guided_record(db, run, feedback_format="compact")
    if damage == "schema":
        del record["result"]["survivors"]
    elif damage == "accounting":
        record["result"]["total_evaluations"] += 1
    else:
        record[damage] = str(uuid.uuid4())
    store = LocalSearchStore(settings.evolution_search_storage_path)
    # Corrupt only this test's isolated artifact to exercise the API integrity boundary.
    (store.root / f'{created["search_id"]}.json').write_text(json.dumps(record))
    response = client.get(endpoint(api_context["own"][0], created["id"]))
    assert response.status_code == 500
    expected = (
        "Stored search observability evidence is invalid."
        if damage in {"schema", "accounting"}
        else "Stored research evidence failed contract verification."
    )
    assert response.json() == {"detail": expected}
