import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.models.evolution_job import EvolutionJob
from backend.models.evolution_run import EvolutionRun
from backend.schemas.evolution import EvolutionRunCreate
from backend.services.experiments import (
    get_dataset_version_for_project,
    get_evaluation_protocol_for_project,
    get_pipeline_version_for_project,
)


def get_evolution_run_for_project(
    db: Session,
    *,
    evolution_run_id: uuid.UUID,
    project_id: uuid.UUID,
) -> EvolutionRun | None:
    statement = select(EvolutionRun).where(
        EvolutionRun.id == evolution_run_id,
        EvolutionRun.project_id == project_id,
    )

    return db.scalar(statement)


def list_evolution_runs_for_project(
    db: Session,
    *,
    project_id: uuid.UUID,
) -> list[EvolutionRun]:
    statement = (
        select(EvolutionRun)
        .where(
            EvolutionRun.project_id == project_id,
        )
        .order_by(
            EvolutionRun.created_at.desc(),
        )
    )

    return list(db.scalars(statement))


def get_evolution_job_for_run(
    db: Session,
    *,
    evolution_run_id: uuid.UUID,
) -> EvolutionJob | None:
    statement = select(EvolutionJob).where(
        EvolutionJob.evolution_run_id == evolution_run_id,
    )

    return db.scalar(statement)


def create_evolution_run(
    db: Session,
    *,
    project_id: uuid.UUID,
    request: EvolutionRunCreate,
) -> EvolutionRun:
    if request.strategy != "mutation_only":
        raise ValueError(
            "The current Web/System evolution workflow supports "
            "mutation_only search."
        )

    dataset_version = get_dataset_version_for_project(
        db,
        dataset_version_id=request.dataset_version_id,
        project_id=project_id,
    )

    if dataset_version is None:
        raise LookupError("Dataset version not found.")

    pipeline_version = get_pipeline_version_for_project(
        db,
        pipeline_version_id=request.pipeline_version_id,
        dataset_version_id=request.dataset_version_id,
        project_id=project_id,
    )

    if pipeline_version is None:
        raise LookupError("Pipeline version not found.")

    evaluation_protocol = get_evaluation_protocol_for_project(
        db,
        evaluation_protocol_id=request.evaluation_protocol_id,
        dataset_version_id=request.dataset_version_id,
        project_id=project_id,
    )

    if evaluation_protocol is None:
        raise LookupError("Evaluation protocol not found.")

    search_id = uuid.uuid4()

    configuration = {
        "offspring_per_parent": request.offspring_per_parent,
        "survivor_count": request.survivor_count,
        "max_generations": request.max_generations,
        "crossover_per_pair": request.crossover_per_pair,
        "max_evaluations": request.max_evaluations,
        "timeout_seconds": request.timeout_seconds,
        "search_timeout_seconds": request.search_timeout_seconds,
        "random_seed": request.random_seed,
    }

    run = EvolutionRun(
        project_id=project_id,
        dataset_version_id=request.dataset_version_id,
        pipeline_version_id=request.pipeline_version_id,
        evaluation_protocol_id=request.evaluation_protocol_id,
        search_id=search_id,
        strategy=request.strategy,
        schema_version="1.0",
        configuration=configuration,
        random_seed=request.random_seed,
        status="queued",
        completed_generations=0,
        total_evaluations=0,
    )

    db.add(run)
    db.flush()

    job = EvolutionJob(
        evolution_run_id=run.id,
        job_type="run_evolution",
        status="queued",
        attempt_count=0,
        max_attempts=3,
    )

    db.add(job)

    db.commit()
    db.refresh(run)

    return run


def get_evolution_progress(
    db: Session,
    *,
    evolution_run_id: uuid.UUID,
    project_id: uuid.UUID,
) -> dict:
    run = get_evolution_run_for_project(
        db,
        evolution_run_id=evolution_run_id,
        project_id=project_id,
    )

    if run is None:
        raise LookupError(
            "Evolution run not found."
        )

    job = get_evolution_job_for_run(
        db,
        evolution_run_id=run.id,
    )

    if job is None:
        raise RuntimeError(
            "Evolution run has no job."
        )

    configuration = run.configuration

    return {
        "evolution_run_id": run.id,
        "search_id": run.search_id,
        "status": run.status,
        "job_status": job.status,
        "completed_generations": (
            run.completed_generations
        ),
        "max_generations": (
            configuration["max_generations"]
        ),
        "total_evaluations": (
            run.total_evaluations
        ),
        "max_evaluations": (
            configuration["max_evaluations"]
        ),
        "best_f1_macro": run.best_f1_macro,
        "best_pipeline_id": (
            run.best_pipeline_id
        ),
        "stop_reason": run.stop_reason,
        "error": (
            run.last_error or job.last_error
        ),
    }
