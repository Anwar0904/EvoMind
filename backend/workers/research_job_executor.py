from __future__ import annotations

from sqlalchemy.orm import Session

from backend.core.config import settings
from backend.core.policy import ResourcePolicy
from backend.experiments.runner import (
    run_local_classification_request,
)
from backend.experiments.storage import (
    LocalExperimentStore,
)
from backend.experiments.validation import (
    validate_experiment_result,
)
from backend.integrations.experiment_request import (
    build_research_experiment_request,
)
from backend.integrations.sql_experiment_resolver import (
    SQLExperimentResolver,
)
from backend.models.experiment import Experiment
from backend.models.job import Job
from backend.workers.errors import TerminalJobError

RESOURCE_POLICY = ResourcePolicy()


def _terminal_failure_message(
    result: dict,
) -> str:
    error = result.get("error")

    if not isinstance(error, dict):
        return "Research execution failed."

    code = error.get("code")
    message = error.get("message")

    if code and message:
        return f"{code}: {message}"

    if message:
        return str(message)

    if code:
        return str(code)

    return "Research execution failed."


def _validate_existing_result(
    result: dict,
    *,
    request: dict,
) -> None:
    errors = validate_experiment_result(result)

    if errors:
        raise TerminalJobError(
            "Stored experiment result violates " f"the research contract: {errors}"
        )

    for field in (
        "experiment_id",
        "project_id",
        "run_id",
    ):
        if result.get(field) != request.get(field):
            raise TerminalJobError(
                "Stored experiment result does not " f"match persisted {field}."
            )


def _handle_terminal_result(
    result: dict,
) -> None:
    status = result.get("status")

    if status == "completed":
        return

    if status == "failed":
        raise TerminalJobError(_terminal_failure_message(result))

    raise TerminalJobError(
        "Research runner returned an unsupported " f"terminal status: {status!r}."
    )


def execute_research_job(
    db: Session,
    job: Job,
) -> None:
    if job.job_type != "run_experiment":
        raise TerminalJobError(f"Unsupported job type: {job.job_type}")

    experiment = db.get(
        Experiment,
        job.experiment_id,
    )

    if experiment is None:
        raise RuntimeError("Job references a missing experiment.")

    request = build_research_experiment_request(experiment)

    store = LocalExperimentStore(settings.experiment_result_storage_path)

    # Idempotency:
    # a previous worker may have persisted the terminal
    # result and crashed before synchronizing the DB job.
    try:
        existing_result = store.load(str(experiment.id))
    except FileNotFoundError:
        existing_result = None

    if existing_result is not None:
        _validate_existing_result(
            existing_result,
            request=request,
        )

        _handle_terminal_result(existing_result)

        return

    resolver = SQLExperimentResolver(
        db,
        project_id=experiment.project_id,
        dataset_version_id=(experiment.dataset_version_id),
    )

    result = run_local_classification_request(
        request,
        resolver,
        store,
        RESOURCE_POLICY,
    )

    _validate_existing_result(
        result,
        request=request,
    )

    _handle_terminal_result(result)
