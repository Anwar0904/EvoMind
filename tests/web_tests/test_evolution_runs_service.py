import uuid

import pytest
from pydantic import ValidationError
from sqlalchemy import select

from backend.database.session import SessionLocal
from backend.models.evolution_job import EvolutionJob
from backend.models.evolution_run import EvolutionRun
from backend.schemas.evolution import EvolutionRunCreate
from backend.services.evolution_runs import (
    create_evolution_run,
    get_evolution_job_for_run,
    get_evolution_run_for_project,
    list_evolution_runs_for_project,
)
from test_research_configurations import (
    client,
    configuration_payload,
    create_project,
    register_and_login,
    upload_dataset,
)


def configured_dataset(project_id):
    version_id = upload_dataset(project_id)
    response = client.post(
        f"/api/v1/projects/{project_id}/research-configurations",
        json=configuration_payload(version_id),
    )
    assert response.status_code == 201
    configuration = response.json()
    return {
        "dataset_version_id": uuid.UUID(version_id),
        "pipeline_version_id": uuid.UUID(configuration["pipeline_version"]["id"]),
        "evaluation_protocol_id": uuid.UUID(
            configuration["evaluation_protocol"]["id"]
        ),
    }


@pytest.fixture(scope="module")
def configurations():
    register_and_login(f"evolution-owner-{uuid.uuid4()}@example.com")
    project_id = create_project()
    own = configured_dataset(project_id)
    other_version = configured_dataset(project_id)

    client.post("/api/v1/auth/logout")
    register_and_login(f"evolution-foreign-{uuid.uuid4()}@example.com")
    foreign_project_id = create_project()
    foreign = configured_dataset(foreign_project_id)
    client.post("/api/v1/auth/logout")
    return uuid.UUID(project_id), own, other_version, uuid.UUID(foreign_project_id), foreign


def test_creates_queued_run_and_exactly_one_job(configurations):
    project_id, own, _, _, _ = configurations
    with SessionLocal() as db:
        run = create_evolution_run(
            db, project_id=project_id, request=EvolutionRunCreate(**own)
        )
        # Reload to check persisted state rather than constructor values.
        run_id = run.id
        db.expunge_all()
        run = db.get(EvolutionRun, run_id)
        assert run is not None
        assert run.project_id == project_id
        for field, value in own.items():
            assert getattr(run, field) == value
        assert run.schema_version == "1.0"
        assert run.strategy == "mutation_only"
        assert run.status == "queued"
        assert run.completed_generations == 0
        assert run.total_evaluations == 0
        assert run.best_f1_macro is None
        assert run.best_pipeline_id is None
        assert run.stop_reason is None
        assert run.last_error is None
        assert run.started_at is None
        assert run.finished_at is None
        assert run.configuration["max_generations"] == 5
        assert run.configuration["max_evaluations"] == 20

        job = get_evolution_job_for_run(db, evolution_run_id=run.id)
        assert job is not None
        assert job.job_type == "run_evolution"
        assert job.status == "queued"
        assert job.attempt_count == 0
        assert job.max_attempts == 3
        jobs = list(db.scalars(select(EvolutionJob).where(
            EvolutionJob.evolution_run_id == run.id
        )))
        assert len(jobs) == 1


def test_search_ids_are_distinct_uuids(configurations):
    project_id, own, _, _, _ = configurations
    with SessionLocal() as db:
        runs = [create_evolution_run(
            db, project_id=project_id, request=EvolutionRunCreate(**own)
        ) for _ in range(2)]
        assert all(isinstance(run.search_id, uuid.UUID) for run in runs)
        assert all(run.search_id.version == 4 for run in runs)
        assert runs[0].search_id != runs[1].search_id
        assert runs[0].id != runs[1].id


def test_persists_requested_bounded_controls(configurations):
    project_id, own, _, _, _ = configurations
    controls = {
        "offspring_per_parent": 3,
        "survivor_count": 4,
        "max_generations": 7,
        "crossover_per_pair": 0,
        "max_evaluations": 12,
        "timeout_seconds": 25.5,
        "search_timeout_seconds": 90.5,
        "random_seed": 2**32 - 1,
    }
    with SessionLocal() as db:
        run = create_evolution_run(
            db, project_id=project_id, request=EvolutionRunCreate(**own, **controls)
        )
        db.refresh(run)
        assert run.configuration == controls
        assert run.random_seed == controls["random_seed"]
        # Requested generations are a ceiling, not fabricated completed progress.
        assert run.completed_generations == 0
        assert run.stop_reason is None


@pytest.mark.parametrize("field,value", [
    ("offspring_per_parent", 0),
    ("survivor_count", 21),
    ("max_generations", 101),
    ("crossover_per_pair", -1),
    ("max_evaluations", 1001),
    ("timeout_seconds", 0),
    ("search_timeout_seconds", 3601),
    ("random_seed", 2**32),
])
def test_rejects_out_of_bounds_controls(configurations, field, value):
    _, own, _, _, _ = configurations
    with pytest.raises(ValidationError):
        EvolutionRunCreate(**own, **{field: value})


def test_rejects_unsupported_strategy_without_persisting(configurations):
    project_id, own, _, _, _ = configurations
    with SessionLocal() as db:
        before = [run.id for run in list_evolution_runs_for_project(db, project_id=project_id)]
        with pytest.raises(ValueError, match="mutation_only"):
            create_evolution_run(
                db, project_id=project_id,
                request=EvolutionRunCreate(**own, strategy="llm_guided"),
            )
        assert [run.id for run in list_evolution_runs_for_project(
            db, project_id=project_id
        )] == before
        assert not db.new


@pytest.mark.parametrize("source,field,message", [
    ("foreign", "dataset_version_id", "Dataset version not found."),
    ("foreign", "pipeline_version_id", "Pipeline version not found."),
    ("foreign", "evaluation_protocol_id", "Evaluation protocol not found."),
    ("other_version", "pipeline_version_id", "Pipeline version not found."),
    ("other_version", "evaluation_protocol_id", "Evaluation protocol not found."),
])
def test_rejects_foreign_or_mismatched_references(
    configurations, source, field, message
):
    project_id, own, other_version, _, foreign = configurations
    references = foreign if source == "foreign" else other_version
    payload = {**own, field: references[field]}
    with SessionLocal() as db:
        before = [run.id for run in list_evolution_runs_for_project(db, project_id=project_id)]
        with pytest.raises(LookupError) as exc:
            create_evolution_run(
                db, project_id=project_id, request=EvolutionRunCreate(**payload)
            )
        assert str(exc.value) == message
        assert [run.id for run in list_evolution_runs_for_project(
            db, project_id=project_id
        )] == before
        assert not db.new


def test_project_scoped_lookup_and_listing(configurations):
    project_id, own, _, foreign_project_id, foreign = configurations
    with SessionLocal() as db:
        run = create_evolution_run(
            db, project_id=project_id, request=EvolutionRunCreate(**own)
        )
        foreign_run = create_evolution_run(
            db, project_id=foreign_project_id, request=EvolutionRunCreate(**foreign)
        )
        assert get_evolution_run_for_project(
            db, evolution_run_id=run.id, project_id=project_id
        ).id == run.id
        assert get_evolution_run_for_project(
            db, evolution_run_id=foreign_run.id, project_id=project_id
        ) is None
        assert get_evolution_run_for_project(
            db, evolution_run_id=run.id, project_id=foreign_project_id
        ) is None
        own_runs = list_evolution_runs_for_project(db, project_id=project_id)
        assert run.id in {item.id for item in own_runs}
        assert foreign_run.id not in {item.id for item in own_runs}
        assert all(item.project_id == project_id for item in own_runs)
        assert get_evolution_run_for_project(
            db, evolution_run_id=uuid.uuid4(), project_id=project_id
        ) is None
        assert list_evolution_runs_for_project(db, project_id=uuid.uuid4()) == []
