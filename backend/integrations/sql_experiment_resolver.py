import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.data.csv_ingestion import (
    convert_csv_numeric_features,
    load_classification_csv,
)
from backend.experiments.resolution import (
    DatasetInputs,
    EvaluationConfig,
    PipelineConfig,
)
from backend.models.dataset import Dataset
from backend.models.dataset_ml_configuration import (
    DatasetMLConfiguration,
)
from backend.models.dataset_version import DatasetVersion
from backend.models.evaluation_protocol import EvaluationProtocol
from backend.models.pipeline_version import PipelineVersion


class SQLExperimentResolver:
    """
    Resolve persisted web-platform configuration into the exact
    research-engine inputs required by ExperimentResolver.
    """

    def __init__(
        self,
        db: Session,
        *,
        project_id: uuid.UUID,
        dataset_version_id: uuid.UUID,
    ):
        self.db = db
        self.project_id = project_id
        self.dataset_version_id = dataset_version_id

    @staticmethod
    def _parse_uuid(
        value: str,
        *,
        label: str,
    ) -> uuid.UUID:
        try:
            return uuid.UUID(value)
        except (TypeError, ValueError):
            raise LookupError(f"Invalid {label} identifier.") from None

    def get_dataset(
        self,
        version_id: str,
    ) -> DatasetInputs:
        requested_id = self._parse_uuid(
            version_id,
            label="dataset version",
        )

        if requested_id != self.dataset_version_id:
            raise LookupError("Dataset version does not match the experiment.")

        statement = (
            select(DatasetVersion)
            .join(
                Dataset,
                Dataset.id == DatasetVersion.dataset_id,
            )
            .where(
                DatasetVersion.id == requested_id,
                Dataset.project_id == self.project_id,
            )
        )

        version = self.db.scalar(statement)

        if version is None:
            raise LookupError("Dataset version not found.")

        configuration = self.db.scalar(
            select(DatasetMLConfiguration).where(
                DatasetMLConfiguration.project_id == self.project_id,
                DatasetMLConfiguration.dataset_version_id == requested_id,
            )
        )

        if configuration is None:
            raise LookupError("Dataset ML configuration not found.")

        if configuration.task_type != "classification":
            raise ValueError("Only classification datasets are currently supported.")

        loaded = load_classification_csv(
            version.stored_path,
            target_column=configuration.target_column,
        )

        converted = convert_csv_numeric_features(
            loaded,
            numeric_columns=list(configuration.numeric_columns),
        )

        conversion = converted.provenance.get("numeric_conversion")

        if not isinstance(conversion, dict):
            raise ValueError(
                "Resolved dataset is missing numeric conversion provenance."
            )

        derived_categorical = list(conversion["categorical_columns"])

        configured_categorical = list(configuration.categorical_columns)

        if set(derived_categorical) != set(configured_categorical):
            raise ValueError(
                "Persisted categorical configuration " "does not match the dataset."
            )

        return DatasetInputs(
            version_id=str(version.id),
            X=converted.X.copy(deep=True),
            y=converted.y.copy(deep=True),
            numeric_columns=list(configuration.numeric_columns),
            categorical_columns=(configured_categorical),
        )

    def get_pipeline(
        self,
        version_id: str,
    ) -> PipelineConfig:
        requested_id = self._parse_uuid(
            version_id,
            label="pipeline version",
        )

        pipeline = self.db.scalar(
            select(PipelineVersion).where(
                PipelineVersion.id == requested_id,
                PipelineVersion.project_id == self.project_id,
                PipelineVersion.dataset_version_id == self.dataset_version_id,
            )
        )

        if pipeline is None:
            raise LookupError("Pipeline version not found.")

        return PipelineConfig(
            version_id=str(pipeline.id),
            specification=dict(pipeline.specification),
        )

    def get_evaluation(
        self,
        version_id: str,
    ) -> EvaluationConfig:
        requested_id = self._parse_uuid(
            version_id,
            label="evaluation protocol",
        )

        protocol = self.db.scalar(
            select(EvaluationProtocol).where(
                EvaluationProtocol.id == requested_id,
                EvaluationProtocol.project_id == self.project_id,
                EvaluationProtocol.dataset_version_id == self.dataset_version_id,
            )
        )

        if protocol is None:
            raise LookupError("Evaluation protocol not found.")

        return EvaluationConfig(
            version_id=str(protocol.id),
            validation_fraction=(protocol.validation_fraction),
        )
