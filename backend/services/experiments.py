import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.core.policy import (
    ResourcePolicy,
    validate_experiment_submission,
)
from backend.models.dataset import Dataset
from backend.models.dataset_version import DatasetVersion
from backend.models.experiment import Experiment
from backend.schemas.experiment import ExperimentCreateRequest
from backend.models.job import Job
from backend.models.evaluation_protocol import (
    EvaluationProtocol,
)
from backend.models.pipeline_version import (
    PipelineVersion,
)

DEFAULT_RESOURCE_POLICY = ResourcePolicy()


def get_dataset_version_for_project(
    db: Session,
    *,
    dataset_version_id: uuid.UUID,
    project_id: uuid.UUID,
) -> DatasetVersion | None:
    statement = (
        select(DatasetVersion)
        .join(
            Dataset,
            Dataset.id == DatasetVersion.dataset_id,
        )
        .where(
            DatasetVersion.id == dataset_version_id,
            Dataset.project_id == project_id,
        )
    )

    return db.scalar(statement)


def get_pipeline_version_for_project(
    db: Session,
    *,
    pipeline_version_id: uuid.UUID,
    dataset_version_id: uuid.UUID,
    project_id: uuid.UUID,
) -> PipelineVersion | None:
    statement = select(PipelineVersion).where(
        PipelineVersion.id == pipeline_version_id,
        PipelineVersion.project_id == project_id,
        PipelineVersion.dataset_version_id == dataset_version_id,
    )

    return db.scalar(statement)


def get_evaluation_protocol_for_project(
    db: Session,
    *,
    evaluation_protocol_id: uuid.UUID,
    dataset_version_id: uuid.UUID,
    project_id: uuid.UUID,
) -> EvaluationProtocol | None:
    statement = select(EvaluationProtocol).where(
        EvaluationProtocol.id == evaluation_protocol_id,
        EvaluationProtocol.project_id == project_id,
        EvaluationProtocol.dataset_version_id == dataset_version_id,
    )

    return db.scalar(statement)


def get_experiment_for_project(
    db: Session,
    *,
    experiment_id: uuid.UUID,
    project_id: uuid.UUID,
) -> Experiment | None:
    statement = select(Experiment).where(
        Experiment.id == experiment_id,
        Experiment.project_id == project_id,
    )

    return db.scalar(statement)


def list_experiments_for_project(
    db: Session,
    *,
    project_id: uuid.UUID,
) -> list[Experiment]:
    statement = (
        select(Experiment)
        .where(
            Experiment.project_id == project_id,
        )
        .order_by(Experiment.created_at.desc())
    )

    return list(db.scalars(statement))


def create_experiment(
    db: Session,
    *,
    project_id: uuid.UUID,
    request: ExperimentCreateRequest,
) -> Experiment:
    dataset_version = get_dataset_version_for_project(
        db,
        dataset_version_id=request.dataset_version_id,
        project_id=project_id,
    )

    if dataset_version is None:
        raise LookupError("Dataset version not found.")
    pipeline_version = get_pipeline_version_for_project(
        db,
        pipeline_version_id=(request.pipeline_version_id),
        dataset_version_id=(request.dataset_version_id),
        project_id=project_id,
    )

    if pipeline_version is None:
        raise LookupError("Pipeline version not found.")

    evaluation_protocol = get_evaluation_protocol_for_project(
        db,
        evaluation_protocol_id=(request.evaluation_protocol_id),
        dataset_version_id=(request.dataset_version_id),
        project_id=project_id,
    )

    if evaluation_protocol is None:
        raise LookupError("Evaluation protocol not found.")

    if request.retry_of_experiment_id is not None:
        retry_experiment = get_experiment_for_project(
            db,
            experiment_id=request.retry_of_experiment_id,
            project_id=project_id,
        )

        if retry_experiment is None:
            raise LookupError("Retry experiment not found.")

    for parent_id in request.parent_experiment_ids:
        parent = get_experiment_for_project(
            db,
            experiment_id=parent_id,
            project_id=project_id,
        )

        if parent is None:
            raise LookupError("Parent experiment not found.")

    experiment_id = uuid.uuid4()
    run_id = uuid.uuid4()

    parent_ids = [str(parent_id) for parent_id in request.parent_experiment_ids]

    research_request = {
        "schema_version": "1.0",
        "experiment_id": str(experiment_id),
        "project_id": str(project_id),
        "run_id": str(run_id),
        "dataset_version_id": str(request.dataset_version_id),
        "pipeline_version_id": str(request.pipeline_version_id),
        "evaluation_protocol_id": str(request.evaluation_protocol_id),
        "random_seed": request.random_seed,
        "resource_limits": (request.resource_limits.model_dump()),
        "parent_experiment_ids": parent_ids,
        "generation": request.generation,
        "retry_of_experiment_id": (
            str(request.retry_of_experiment_id)
            if request.retry_of_experiment_id
            else None
        ),
    }

    errors = validate_experiment_submission(
        research_request,
        DEFAULT_RESOURCE_POLICY,
    )

    if errors:
        raise ValueError(f"Invalid experiment submission: {errors}")

    experiment = Experiment(
        id=experiment_id,
        project_id=project_id,
        dataset_version_id=request.dataset_version_id,
        run_id=run_id,
        pipeline_version_id=request.pipeline_version_id,
        evaluation_protocol_id=(request.evaluation_protocol_id),
        schema_version="1.0",
        random_seed=request.random_seed,
        resource_limits=(request.resource_limits.model_dump()),
        parent_experiment_ids=parent_ids,
        generation=request.generation,
        retry_of_experiment_id=(request.retry_of_experiment_id),
        status="queued",
    )

    job = Job(
        experiment_id=experiment_id,
        job_type="run_experiment",
        status="queued",
        attempt_count=0,
        max_attempts=3,
    )

    db.add_all(
        [
            experiment,
            job,
        ]
    )

    db.commit()
    db.refresh(experiment)

    return experiment
