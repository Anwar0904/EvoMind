import uuid
from copy import deepcopy

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.data.csv_ingestion import (
    convert_csv_numeric_features,
    load_classification_csv,
)
from backend.ml.validation import validate_pipeline
from backend.evaluation.splitting import split_classification_data
from backend.models.dataset import Dataset
from backend.models.dataset_ml_configuration import (
    DatasetMLConfiguration,
)
from backend.models.dataset_version import DatasetVersion
from backend.models.evaluation_protocol import (
    EvaluationProtocol,
)
from backend.models.pipeline_version import (
    PipelineVersion,
)
from backend.schemas.research_configuration import (
    ResearchConfigurationCreateRequest,
)


class ResearchConfigurationConflictError(RuntimeError):
    """Raised when an immutable dataset configuration conflicts."""


def get_dataset_version_for_project(
    db: Session,
    *,
    project_id: uuid.UUID,
    dataset_version_id: uuid.UUID,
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


def list_pipeline_versions(
    db: Session,
    *,
    project_id: uuid.UUID,
    dataset_version_id: uuid.UUID,
) -> list[PipelineVersion]:
    statement = (
        select(PipelineVersion)
        .where(
            PipelineVersion.project_id == project_id,
            PipelineVersion.dataset_version_id == dataset_version_id,
        )
        .order_by(PipelineVersion.created_at.desc())
    )

    return list(db.scalars(statement).all())


def list_evaluation_protocols(
    db: Session,
    *,
    project_id: uuid.UUID,
    dataset_version_id: uuid.UUID,
) -> list[EvaluationProtocol]:
    statement = (
        select(EvaluationProtocol)
        .where(
            EvaluationProtocol.project_id == project_id,
            EvaluationProtocol.dataset_version_id == dataset_version_id,
        )
        .order_by(EvaluationProtocol.created_at.desc())
    )

    return list(db.scalars(statement).all())


def _validate_dataset_configuration(
    *,
    version: DatasetVersion,
    request: ResearchConfigurationCreateRequest,
) -> tuple[list[str], list[str]]:
    loaded = load_classification_csv(
        version.stored_path,
        target_column=request.target_column,
    )

    converted = convert_csv_numeric_features(
        loaded,
        numeric_columns=list(request.numeric_columns),
    )

    conversion = converted.provenance.get("numeric_conversion")

    if not isinstance(conversion, dict):
        raise ValueError("Numeric feature conversion metadata is unavailable.")

    validated_numeric = list(conversion["numeric_columns"])

    validated_categorical = list(conversion["categorical_columns"])

    if set(request.categorical_columns) != set(validated_categorical):
        raise ValueError(
            "Categorical columns must contain exactly "
            "the non-target features not selected as numeric."
        )

    try:
        split_classification_data(
            converted.X,
            converted.y,
            validation_fraction=request.validation_fraction,
            random_seed=42,
        )
    except ValueError as exc:
        raise ValueError(
            "Dataset target is not suitable for the requested "
            f"classification validation split: {exc}"
        ) from exc

    return (
        validated_numeric,
        validated_categorical,
    )


def _validate_pipeline(
    specification: dict,
) -> dict:
    specification = deepcopy(specification)

    errors = validate_pipeline(specification)

    if errors:
        raise ValueError(f"Invalid pipeline specification: {errors}")

    return specification


def _resolve_or_create_ml_configuration(
    db: Session,
    *,
    project_id: uuid.UUID,
    dataset_version_id: uuid.UUID,
    request: ResearchConfigurationCreateRequest,
    numeric_columns: list[str],
    categorical_columns: list[str],
) -> DatasetMLConfiguration:
    existing = get_ml_configuration(
        db,
        project_id=project_id,
        dataset_version_id=dataset_version_id,
    )

    if existing is not None:
        same_configuration = (
            existing.schema_version == "1.0"
            and existing.task_type == request.task_type
            and existing.target_column == request.target_column
            and existing.numeric_columns == numeric_columns
            and existing.categorical_columns == categorical_columns
        )

        if not same_configuration:
            raise ResearchConfigurationConflictError(
                "This dataset version already has "
                "a different immutable ML configuration."
            )

        return existing

    configuration = DatasetMLConfiguration(
        project_id=project_id,
        dataset_version_id=dataset_version_id,
        schema_version="1.0",
        task_type=request.task_type,
        target_column=request.target_column,
        numeric_columns=list(numeric_columns),
        categorical_columns=list(categorical_columns),
    )

    db.add(configuration)

    return configuration


def create_research_configuration(
    db: Session,
    *,
    project_id: uuid.UUID,
    request: ResearchConfigurationCreateRequest,
) -> tuple[
    DatasetMLConfiguration,
    PipelineVersion,
    EvaluationProtocol,
]:
    version = get_dataset_version_for_project(
        db,
        project_id=project_id,
        dataset_version_id=(request.dataset_version_id),
    )

    if version is None:
        raise LookupError("Dataset version not found.")

    (
        numeric_columns,
        categorical_columns,
    ) = _validate_dataset_configuration(
        version=version,
        request=request,
    )

    specification = _validate_pipeline(request.pipeline_specification)

    if specification.get("task_type") != request.task_type:
        raise ValueError(
            "Pipeline task type does not match " "the dataset ML configuration."
        )

    ml_configuration = _resolve_or_create_ml_configuration(
        db,
        project_id=project_id,
        dataset_version_id=(request.dataset_version_id),
        request=request,
        numeric_columns=numeric_columns,
        categorical_columns=(categorical_columns),
    )

    pipeline_version = PipelineVersion(
        project_id=project_id,
        dataset_version_id=(request.dataset_version_id),
        schema_version="1.0",
        specification=specification,
    )

    evaluation_protocol = EvaluationProtocol(
        project_id=project_id,
        dataset_version_id=(request.dataset_version_id),
        schema_version="1.0",
        validation_fraction=(request.validation_fraction),
    )

    db.add_all(
        [
            pipeline_version,
            evaluation_protocol,
        ]
    )

    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()

        raise ResearchConfigurationConflictError(
            "Research configuration could not "
            "be created because the dataset "
            "configuration changed concurrently."
        ) from exc

    db.refresh(ml_configuration)
    db.refresh(pipeline_version)
    db.refresh(evaluation_protocol)

    return (
        ml_configuration,
        pipeline_version,
        evaluation_protocol,
    )


def get_research_configuration_bundle(
    db: Session,
    *,
    project_id: uuid.UUID,
    dataset_version_id: uuid.UUID,
) -> tuple[
    DatasetMLConfiguration,
    list[PipelineVersion],
    list[EvaluationProtocol],
]:
    version = get_dataset_version_for_project(
        db,
        project_id=project_id,
        dataset_version_id=dataset_version_id,
    )

    if version is None:
        raise LookupError("Dataset version not found.")

    configuration = get_ml_configuration(
        db,
        project_id=project_id,
        dataset_version_id=dataset_version_id,
    )

    if configuration is None:
        raise LookupError("Research configuration not found.")

    return (
        configuration,
        list_pipeline_versions(
            db,
            project_id=project_id,
            dataset_version_id=(dataset_version_id),
        ),
        list_evaluation_protocols(
            db,
            project_id=project_id,
            dataset_version_id=(dataset_version_id),
        ),
    )
