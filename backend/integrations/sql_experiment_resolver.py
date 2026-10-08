import uuid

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

from backend.services.datasets import get_dataset_version_for_project
from backend.services.research_resources import (
    get_evaluation_protocol_for_project,
    get_ml_configuration,
    get_pipeline_version_for_project,
)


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

        version = get_dataset_version_for_project(
            self.db,
            dataset_version_id=requested_id,
            project_id=self.project_id,
        )

        if version is None:
            raise LookupError("Dataset version not found.")

        configuration = get_ml_configuration(
            self.db,
            project_id=self.project_id,
            dataset_version_id=requested_id,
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

        pipeline = get_pipeline_version_for_project(
            self.db,
            pipeline_version_id=requested_id,
            project_id=self.project_id,
            dataset_version_id=self.dataset_version_id,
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

        protocol = get_evaluation_protocol_for_project(
            self.db,
            evaluation_protocol_id=requested_id,
            project_id=self.project_id,
            dataset_version_id=self.dataset_version_id,
        )

        if protocol is None:
            raise LookupError("Evaluation protocol not found.")

        return EvaluationConfig(
            version_id=str(protocol.id),
            validation_fraction=(protocol.validation_fraction),
        )
