from backend.core.validation import validate_experiment_request
from backend.models.experiment import Experiment


def build_research_experiment_request(
    experiment: Experiment,
) -> dict:
    """Build the canonical research-engine request from persisted state."""

    payload = {
        "schema_version": experiment.schema_version,
        "experiment_id": str(experiment.id),
        "project_id": str(experiment.project_id),
        "run_id": str(experiment.run_id),
        "dataset_version_id": str(
            experiment.dataset_version_id
        ),
        "pipeline_version_id": str(
            experiment.pipeline_version_id
        ),
        "evaluation_protocol_id": str(
            experiment.evaluation_protocol_id
        ),
        "random_seed": experiment.random_seed,
        "resource_limits": dict(
            experiment.resource_limits
        ),
        "parent_experiment_ids": list(
            experiment.parent_experiment_ids
        ),
        "generation": experiment.generation,
        "retry_of_experiment_id": (
            str(experiment.retry_of_experiment_id)
            if experiment.retry_of_experiment_id
            else None
        ),
    }

    errors = validate_experiment_request(payload)

    if errors:
        raise ValueError(
            f"Persisted experiment violates research contract: {errors}"
        )

    return payload
