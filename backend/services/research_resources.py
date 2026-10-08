import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.models.dataset_ml_configuration import DatasetMLConfiguration
from backend.models.evaluation_protocol import EvaluationProtocol
from backend.models.pipeline_version import PipelineVersion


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


def get_ml_configuration(
    db: Session,
    *,
    project_id: uuid.UUID,
    dataset_version_id: uuid.UUID,
) -> DatasetMLConfiguration | None:
    statement = select(DatasetMLConfiguration).where(
        DatasetMLConfiguration.project_id == project_id,
        DatasetMLConfiguration.dataset_version_id == dataset_version_id,
    )

    return db.scalar(statement)
