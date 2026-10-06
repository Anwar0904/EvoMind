import uuid
from datetime import datetime, timedelta, timezone

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.models.evolution_job import EvolutionJob
from backend.models.evolution_run import EvolutionRun


def get_job_for_evolution_run(
    db: Session,
    *,
    evolution_run_id: uuid.UUID,
) -> EvolutionJob | None:
    statement = select(EvolutionJob).where(
        EvolutionJob.evolution_run_id
        == evolution_run_id,
    )

    return db.scalar(statement)


def claim_next_evolution_job(
    db: Session,
    *,
    worker_id: str,
) -> EvolutionJob | None:
    if (
        not isinstance(worker_id, str)
        or not worker_id.strip()
    ):
        raise ValueError(
            "worker_id must be a nonempty string."
        )

    statement = (
        select(EvolutionJob)
        .where(
            EvolutionJob.status == "queued",
            EvolutionJob.available_at <= func.now(),
            EvolutionJob.attempt_count
            < EvolutionJob.max_attempts,
        )
        .order_by(
            EvolutionJob.available_at.asc(),
            EvolutionJob.created_at.asc(),
            EvolutionJob.id.asc(),
        )
        .with_for_update(
            skip_locked=True,
        )
        .limit(1)
    )

    job = db.scalar(statement)

    if job is None:
        db.rollback()
        return None

    run = db.get(
        EvolutionRun,
        job.evolution_run_id,
    )

    if run is None:
        db.rollback()
        raise RuntimeError(
            "Evolution job references a missing run."
        )

    now = datetime.now(timezone.utc)

    job.status = "processing"
    job.worker_id = worker_id.strip()
    job.locked_at = now
    job.attempt_count += 1

    run.status = "running"
    run.last_error = None

    if run.started_at is None:
        run.started_at = now

    db.commit()
    db.refresh(job)

    return job


def mark_evolution_job_completed(
    db: Session,
    *,
    job: EvolutionJob,
) -> EvolutionJob:
    if job.status != "processing":
        raise ValueError(
            "Only a processing evolution job "
            "can be completed."
        )

    run = db.get(
        EvolutionRun,
        job.evolution_run_id,
    )

    if run is None:
        db.rollback()
        raise RuntimeError(
            "Evolution job references a missing run."
        )

    finished_at = datetime.now(timezone.utc)

    job.status = "completed"
    job.finished_at = finished_at
    job.locked_at = None
    job.worker_id = None
    job.last_error = None

    run.status = "completed"
    run.finished_at = finished_at
    run.last_error = None

    db.commit()
    db.refresh(job)

    return job


def mark_evolution_job_failed(
    db: Session,
    *,
    job: EvolutionJob,
    error_message: str,
) -> EvolutionJob:
    if job.status != "processing":
        raise ValueError(
            "Only a processing evolution job can fail."
        )

    if (
        not isinstance(error_message, str)
        or not error_message.strip()
    ):
        raise ValueError(
            "A nonempty error message is required."
        )

    run = db.get(
        EvolutionRun,
        job.evolution_run_id,
    )

    if run is None:
        db.rollback()
        raise RuntimeError(
            "Evolution job references a missing run."
        )

    finished_at = datetime.now(timezone.utc)
    message = error_message.strip()[:2000]

    job.status = "failed"
    job.last_error = message
    job.finished_at = finished_at
    job.locked_at = None
    job.worker_id = None

    run.status = "failed"
    run.last_error = message
    run.finished_at = finished_at

    db.commit()
    db.refresh(job)

    return job


def retry_or_fail_evolution_job(
    db: Session,
    *,
    job: EvolutionJob,
    error_message: str,
    retry_delay_seconds: int = 5,
) -> EvolutionJob:
    if job.status != "processing":
        raise ValueError(
            "Only a processing evolution job can "
            "be retried or failed."
        )

    if (
        not isinstance(error_message, str)
        or not error_message.strip()
    ):
        raise ValueError(
            "A nonempty error message is required."
        )

    if (
        type(retry_delay_seconds) is not int
        or retry_delay_seconds < 0
    ):
        raise ValueError(
            "retry_delay_seconds must be a "
            "nonnegative integer."
        )

    run = db.get(
        EvolutionRun,
        job.evolution_run_id,
    )

    if run is None:
        db.rollback()
        raise RuntimeError(
            "Evolution job references a missing run."
        )

    message = error_message.strip()[:2000]

    job.last_error = message
    job.locked_at = None
    job.worker_id = None

    run.last_error = message

    if job.attempt_count >= job.max_attempts:
        finished_at = datetime.now(timezone.utc)

        job.status = "failed"
        job.finished_at = finished_at

        run.status = "failed"
        run.finished_at = finished_at

    else:
        job.status = "queued"
        job.available_at = (
            datetime.now(timezone.utc)
            + timedelta(
                seconds=retry_delay_seconds
            )
        )
        job.finished_at = None

        run.status = "queued"
        run.finished_at = None

    db.commit()
    db.refresh(job)

    return job


def recover_stale_evolution_jobs(
    db: Session,
    *,
    stale_after_seconds: int,
) -> int:
    if (
        type(stale_after_seconds) is not int
        or stale_after_seconds < 1
    ):
        raise ValueError(
            "stale_after_seconds must be "
            "a positive integer."
        )

    cutoff = (
        datetime.now(timezone.utc)
        - timedelta(
            seconds=stale_after_seconds
        )
    )

    statement = (
        select(EvolutionJob)
        .where(
            EvolutionJob.status == "processing",
            EvolutionJob.locked_at.is_not(None),
            EvolutionJob.locked_at <= cutoff,
        )
        .order_by(
            EvolutionJob.locked_at.asc()
        )
        .with_for_update(
            skip_locked=True,
        )
    )

    jobs = list(db.scalars(statement))

    recovered = 0

    for job in jobs:
        run = db.get(
            EvolutionRun,
            job.evolution_run_id,
        )

        if run is None:
            continue

        job.worker_id = None
        job.locked_at = None

        if job.attempt_count >= job.max_attempts:
            finished_at = datetime.now(
                timezone.utc
            )

            message = (
                "Evolution job exceeded the "
                "maximum attempts after worker "
                "recovery."
            )

            job.status = "failed"
            job.finished_at = finished_at
            job.last_error = message

            run.status = "failed"
            run.last_error = message
            run.finished_at = finished_at

        else:
            message = (
                "Previous evolution worker "
                "became unavailable."
            )

            job.status = "queued"
            job.available_at = datetime.now(
                timezone.utc
            )
            job.finished_at = None
            job.last_error = message

            run.status = "queued"
            run.last_error = message
            run.finished_at = None

        recovered += 1

    db.commit()

    return recovered
