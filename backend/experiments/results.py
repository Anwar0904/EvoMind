from datetime import datetime, timezone

from backend.core.validation import validate_experiment_request
from backend.experiments.storage import LocalExperimentStore
from backend.experiments.validation import validate_experiment_result


def completed_classification_result(
    request: dict,
    metrics: dict,
    duration_seconds: float,
) -> dict:
    """Build a contract-valid terminal result for a completed run."""
    request_errors = validate_experiment_request(request)
    if request_errors:
        raise ValueError(f"Invalid experiment request: {request_errors}")

    result = {
        "schema_version": "1.0",
        "experiment_id": request["experiment_id"],
        "project_id": request["project_id"],
        "run_id": request["run_id"],
        "status": "completed",
        "finished_at": (
            datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        ),
        "duration_seconds": duration_seconds,
        "validation_metrics": metrics,
        "error": None,
    }
    result_errors = validate_experiment_result(result)
    if result_errors:
        raise ValueError(f"Invalid experiment result: {result_errors}")
    return result


def save_completed_result(
    result: dict,
    store: LocalExperimentStore,
):
    """Validate and save one completed result without overwriting it."""
    errors = validate_experiment_result(result)
    if errors:
        raise ValueError(f"Invalid experiment result: {errors}")
    if result["status"] != "completed":
        raise ValueError("Expected a completed experiment result.")
    return store.save(result)
