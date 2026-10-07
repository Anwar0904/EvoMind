import json
import uuid
from datetime import datetime, timezone

import pytest
from sqlalchemy import delete, select

from backend.core.config import settings
from backend.database.session import SessionLocal
from backend.evolution.lineage import pipeline_id
from backend.evolution.records import load_search_record
from backend.evolution.storage import LocalSearchStore
from backend.integrations import evolution_search
from backend.models.evolution_job import EvolutionJob
from backend.models.evolution_run import EvolutionRun
from backend.workers.evolution_worker import process_next_evolution_job
from backend.workers.research_evolution_executor import execute_research_evolution_job
from evolution_helpers import create_balanced_configuration
from test_evolution_runs_service import configured_dataset
from test_research_configurations import client, create_project


@pytest.fixture(scope="module")
def api_context():
    own = create_balanced_configuration(logout=False)
    own_cookies = dict(client.cookies)
    other_project = uuid.UUID(create_project())
    other = (other_project, configured_dataset(str(other_project)), {})
    foreign = create_balanced_configuration(logout=False)
    foreign_cookies = dict(client.cookies)
    client.cookies.clear()
    return {
        "own": own, "other": other, "foreign": foreign,
        "own_cookies": own_cookies, "foreign_cookies": foreign_cookies,
    }


@pytest.fixture(autouse=True)
def authenticate_owner(api_context):
    client.cookies.clear()
    client.cookies.update(api_context["own_cookies"])
    yield
    client.cookies.clear()


def base(project_id):
    return f"/api/v1/projects/{project_id}/evolution-runs"


def payload(configuration):
    return {
        **{name: str(value) for name, value in configuration[1].items()},
        "strategy": "mutation_only",
        "offspring_per_parent": 1,
        "survivor_count": 1,
        "max_generations": 2,
        "crossover_per_pair": 0,
        "max_evaluations": 4,
        "timeout_seconds": 20,
        "search_timeout_seconds": 60,
        "random_seed": 42,
    }


@pytest.fixture
def api_run_factory(api_context):
    created = []
    def create(kind="own"):
        configuration = api_context[kind]
        cookies = api_context["foreign_cookies" if kind == "foreign" else "own_cookies"]
        client.cookies.clear()
        client.cookies.update(cookies)
        response = client.post(base(configuration[0]), json=payload(configuration))
        assert response.status_code == 201, response.text
        run = response.json()
        created.append(uuid.UUID(run["id"]))
        client.cookies.clear()
        client.cookies.update(api_context["own_cookies"])
        return run
    yield create
    with SessionLocal() as db:
        db.execute(delete(EvolutionRun).where(EvolutionRun.id.in_(created)))
        db.commit()


@pytest.mark.parametrize("method,suffix", [
    ("POST", ""), ("GET", ""), ("GET", "/{id}"),
    ("GET", "/{id}/progress"), ("GET", "/{id}/result"),
])
def test_all_endpoints_require_authentication(api_context, method, suffix):
    client.cookies.clear()
    url = base(api_context["own"][0]) + suffix.format(id=uuid.uuid4())
    response = client.request(method, url, json=payload(api_context["own"]) if method == "POST" else None)
    assert response.status_code == 401


@pytest.mark.parametrize("method,suffix", [
    ("POST", ""), ("GET", ""), ("GET", "/{id}"),
    ("GET", "/{id}/progress"), ("GET", "/{id}/result"),
])
def test_foreign_project_returns_404(api_context, method, suffix):
    url = base(api_context["foreign"][0]) + suffix.format(id=uuid.uuid4())
    response = client.request(method, url, json=payload(api_context["foreign"]) if method == "POST" else None)
    assert response.status_code == 404
    assert response.json()["detail"] == "Project not found"


def test_create_queues_one_job_without_inline_execution(api_context, api_run_factory, monkeypatch):
    def unexpected_execution(*args, **kwargs):
        pytest.fail("An API request must not execute evolution inline.")
    monkeypatch.setattr(evolution_search, "run_population_search", unexpected_execution)
    run = api_run_factory()
    assert run["status"] == "queued"
    assert run["completed_generations"] == run["total_evaluations"] == 0
    assert run["best_f1_macro"] is run["best_pipeline_id"] is run["stop_reason"] is None
    assert run["started_at"] is run["finished_at"] is None
    assert run["configuration"]["max_evaluations"] == 4
    with SessionLocal() as db:
        jobs = list(db.scalars(select(EvolutionJob).where(EvolutionJob.evolution_run_id == uuid.UUID(run["id"]))))
        assert len(jobs) == 1
        assert jobs[0].status == "queued"
        assert jobs[0].job_type == "run_evolution"
        assert jobs[0].attempt_count == 0


def test_unsupported_strategy_is_422_without_saving(api_context):
    request = {**payload(api_context["own"]), "strategy": "llm_guided"}
    response = client.post(base(api_context["own"][0]), json=request)
    assert response.status_code == 422
    assert "mutation_only" in response.json()["detail"]


@pytest.mark.parametrize("kind", ["other", "foreign"])
@pytest.mark.parametrize("field", ["dataset_version_id", "pipeline_version_id", "evaluation_protocol_id"])
def test_creation_rejects_wrong_project_references(api_context, kind, field):
    request = payload(api_context["own"])
    request[field] = str(api_context[kind][1][field])
    response = client.post(base(api_context["own"][0]), json=request)
    assert response.status_code == 404


def test_list_and_detail_are_project_scoped(api_context, api_run_factory):
    own = api_run_factory()
    other = api_run_factory("other")
    foreign = api_run_factory("foreign")
    response = client.get(base(api_context["own"][0]))
    assert response.status_code == 200
    entries = response.json()
    assert own["id"] in {item["id"] for item in entries}
    assert other["id"] not in {item["id"] for item in entries}
    assert foreign["id"] not in {item["id"] for item in entries}
    assert all(item["project_id"] == str(api_context["own"][0]) for item in entries)
    detail = client.get(base(api_context["own"][0]) + f"/{own['id']}")
    assert detail.status_code == 200
    assert detail.json() == own


@pytest.mark.parametrize("suffix", ["", "/progress", "/result"])
@pytest.mark.parametrize("kind", ["other", "foreign"])
def test_cross_project_run_reads_are_hidden(api_context, api_run_factory, suffix, kind):
    run = api_run_factory(kind)
    response = client.get(base(api_context["own"][0]) + f"/{run['id']}" + suffix)
    assert response.status_code == 404


def test_pending_progress_and_result_are_truthful(api_context, api_run_factory, evolution_artifacts):
    run = api_run_factory()
    url = base(api_context["own"][0]) + f"/{run['id']}"
    response = client.get(url + "/progress")
    assert response.status_code == 200
    progress = response.json()
    assert progress == {
        "evolution_run_id": run["id"], "search_id": run["search_id"],
        "status": "queued", "job_status": "queued",
        "completed_generations": 0, "max_generations": 2,
        "total_evaluations": 0, "max_evaluations": 4,
        "best_f1_macro": None, "best_pipeline_id": None,
        "stop_reason": None, "error": None,
    }
    response = client.get(url + "/result")
    assert response.status_code == 200
    assert response.json() == {
        "search_id": run["search_id"], "status": "queued", "result_available": False,
        "stop_reason": None, "duration_seconds": None, "total_evaluations": 0,
        "best_candidate": None, "generations": [], "error": None,
    }
    with SessionLocal() as db:
        persisted = db.get(EvolutionRun, uuid.UUID(run["id"]))
        job = db.scalar(select(EvolutionJob).where(EvolutionJob.evolution_run_id == persisted.id))
        persisted.status = "running"
        job.status = "processing"
        db.commit()
    assert client.get(url + "/progress").json()["job_status"] == "processing"
    result = client.get(url + "/result")
    assert result.status_code == 200
    assert result.json()["status"] == "running"
    assert result.json()["result_available"] is False


def test_real_worker_results_and_historical_reads(
    api_context, api_run_factory, evolution_artifacts, monkeypatch,
):
    created = api_run_factory()
    run_id = uuid.UUID(created["id"])
    with SessionLocal() as db:
        job = db.scalar(select(EvolutionJob).where(EvolutionJob.evolution_run_id == run_id))
        job.available_at = datetime(1900, 1, 1, tzinfo=timezone.utc)
        db.commit()
    assert process_next_evolution_job(worker_id="api-evolution-worker", executor=execute_research_evolution_job)
    store = LocalSearchStore(settings.evolution_search_storage_path)
    record = load_search_record(created["search_id"], store)
    result = record["result"]
    url = base(api_context["own"][0]) + f"/{run_id}"
    response = client.get(url + "/result")
    assert response.status_code == 200
    projection = response.json()
    assert projection["search_id"] == created["search_id"]
    assert projection["status"] == "completed"
    assert projection["result_available"] is True
    assert projection["stop_reason"] == result["stop_reason"]
    assert projection["duration_seconds"] == result["duration_seconds"]
    assert projection["total_evaluations"] == result["total_evaluations"]
    assert projection["best_candidate"] == {
        "pipeline_id": pipeline_id(result["best_pipeline"]),
        "pipeline": result["best_pipeline"],
        "metrics": result["survivors"][0]["metrics"],
        "converged": result["survivors"][0]["converged"],
    }
    assert len(projection["generations"]) == len(result["history"])
    for summary, generation in zip(projection["generations"], result["history"]):
        assert summary == {
            "generation": generation["generation"],
            "candidate_count": len(generation["candidate_pipelines"]),
            "successful_count": len(generation["population"]["ranked"]),
            "failed_count": len(generation["population"]["failures"]),
            "survivor_count": len(generation["survivors"]),
            "new_evaluations": generation["new_evaluations"],
            "total_evaluations": generation["total_evaluations"],
            "best_f1_macro": generation["population"]["ranked"][0]["metrics"]["f1_macro"],
        }
    assert "result" not in projection
    assert "history" not in projection
    progress = client.get(url + "/progress").json()
    assert progress["status"] == progress["job_status"] == "completed"
    assert progress["completed_generations"] == len(result["history"])
    assert progress["total_evaluations"] == result["total_evaluations"]
    assert progress["best_f1_macro"] == projection["best_candidate"]["metrics"]["f1_macro"]
    assert progress["best_pipeline_id"] == projection["best_candidate"]["pipeline_id"]
    assert progress["stop_reason"] == result["stop_reason"]
    assert progress["completed_generations"] < progress["max_generations"]

    def unexpected_search(*args, **kwargs):
        pytest.fail("Historical API reads must not rerun research.")
    monkeypatch.setattr(evolution_search, "run_population_search", unexpected_search)
    assert client.get(url + "/result").json() == projection
    assert store.load(created["search_id"]) == record

    # Tampering tests use isolated test artifacts and never overwrite real history.
    path = evolution_artifacts / "searches" / f"{created['search_id']}.json"
    record["dataset_version_id"] = str(uuid.uuid4())
    path.write_text(json.dumps(record))
    response = client.get(url + "/result")
    assert response.status_code == 500
    assert response.json()["detail"] == "Stored research evidence failed contract verification."
    path.write_text(json.dumps({"search_id": created["search_id"]}))
    response = client.get(url + "/result")
    assert response.status_code == 500
    assert response.json()["detail"] == "Stored research evidence failed contract verification."
