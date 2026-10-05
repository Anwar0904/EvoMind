import uuid
from datetime import datetime, timedelta, timezone

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.models.job import Job
from backend.models.experiment import Experiment


def get_job_for_experiment(
    db: Session,
    *,
    experiment_id: uuid.UUID,
) -> Job | None:
    statement = select(Job).where(
        Job.experiment_id == experiment_id,
    )

    return db.scalar(statement)


def list_jobs(
    db: Session,
) -> list[Job]:
    statement = select(Job).order_by(Job.created_at.asc())

    return list(db.scalars(statement))


def claim_next_job(
    db: Session,
    *,
    worker_id: str,
) -> Job | None:
    if not isinstance(worker_id, str) or not worker_id.strip():
        raise ValueError("worker_id must be a nonempty string.")

    statement = (
        select(Job)
        .where(
            Job.status == "queued",
            Job.available_at <= func.now(),
            Job.attempt_count < Job.max_attempts,
        )
        .order_by(
            Job.available_at.asc(),
            Job.created_at.asc(),
            Job.id.asc(),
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

    job.status = "processing"
    job.worker_id = worker_id.strip()
    job.locked_at = datetime.now(timezone.utc)
    job.attempt_count += 1
    experiment = db.get(
        Experiment,
        job.experiment_id,
    )

    if experiment is None:
        db.rollback()
        raise RuntimeError("Job references a missing experiment.")

    experiment.status = "running"

    if experiment.started_at is None:
        experiment.started_at = datetime.now(timezone.utc)

    db.commit()
    db.refresh(job)

    return job


def mark_job_completed(
    db: Session,
    *,
    job: Job,
) -> Job:
    if job.status != "processing":
        raise ValueError("Only a processing job can be completed.")

    experiment = db.get(
        Experiment,
        job.experiment_id,
    )

    if experiment is None:
        db.rollback()
        raise RuntimeError("Job references a missing experiment.")

    finished_at = datetime.now(timezone.utc)

    job.status = "completed"
    job.finished_at = finished_at
    job.locked_at = None
    job.worker_id = None
    job.last_error = None

    experiment.status = "completed"
    experiment.finished_at = finished_at

    db.commit()
    db.refresh(job)

    return job


def mark_job_failed(
    db: Session,
    *,
    job: Job,
    error_message: str,
) -> Job:
    if job.status != "processing":
        raise ValueError("Only a processing job can fail.")

    if not isinstance(error_message, str) or not error_message.strip():
        raise ValueError("A nonempty error message is required.")

    experiment = db.get(
        Experiment,
        job.experiment_id,
    )

    if experiment is None:
        db.rollback()
        raise RuntimeError("Job references a missing experiment.")

    finished_at = datetime.now(timezone.utc)

    job.status = "failed"
    job.last_error = error_message.strip()[:2000]
    job.finished_at = finished_at
    job.locked_at = None
    job.worker_id = None

    experiment.status = "failed"
    experiment.finished_at = finished_at

    db.commit()
    db.refresh(job)

    return job


def retry_or_fail_job(
    db: Session,
    *,
    job: Job,
    error_message: str,
    retry_delay_seconds: int = 5,
) -> Job:
    if job.status != "processing":
        raise ValueError("Only a processing job can be retried or failed.")

    if not isinstance(error_message, str) or not error_message.strip():
        raise ValueError("A nonempty error message is required.")

    if type(retry_delay_seconds) is not int or retry_delay_seconds < 0:
        raise ValueError("retry_delay_seconds must be a nonnegative integer.")

    experiment = db.get(
        Experiment,
        job.experiment_id,
    )

    if experiment is None:
        db.rollback()
        raise RuntimeError("Job references a missing experiment.")

    job.last_error = error_message.strip()[:2000]
    job.locked_at = None
    job.worker_id = None

    if job.attempt_count >= job.max_attempts:
        finished_at = datetime.now(timezone.utc)

        job.status = "failed"
        job.finished_at = finished_at

        experiment.status = "failed"
        experiment.finished_at = finished_at

    else:
        job.status = "queued"
        job.available_at = datetime.now(timezone.utc) + timedelta(
            seconds=retry_delay_seconds
        )
        job.finished_at = None

        experiment.status = "queued"
        experiment.finished_at = None

    db.commit()
    db.refresh(job)

    return job


def recover_stale_jobs(
    db: Session,
    *,
    stale_after_seconds: int = 300,
) -> int:
    if type(stale_after_seconds) is not int or stale_after_seconds < 1:
        raise ValueError("stale_after_seconds must be a positive integer.")

    cutoff = datetime.now(timezone.utc) - timedelta(seconds=stale_after_seconds)

    statement = (
        select(Job)
        .where(
            Job.status == "processing",
            Job.locked_at.is_not(None),
            Job.locked_at <= cutoff,
        )
        .order_by(Job.locked_at.asc())
        .with_for_update(
            skip_locked=True,
        )
    )

    jobs = list(db.scalars(statement))
    recovered = 0

    for job in jobs:
        experiment = db.get(
            Experiment,
            job.experiment_id,
        )

        if experiment is None:
            continue

        job.worker_id = None
        job.locked_at = None

        if job.attempt_count >= job.max_attempts:
            finished_at = datetime.now(timezone.utc)

            job.status = "failed"
            job.finished_at = finished_at
            job.last_error = (
                "Job exceeded the maximum attempts after " "worker recovery."
            )

            experiment.status = "failed"
            experiment.finished_at = finished_at

        else:
            job.status = "queued"
            job.available_at = datetime.now(timezone.utc)
            job.finished_at = None
            job.last_error = "Previous worker became unavailable."

            experiment.status = "queued"
            experiment.finished_at = None

        recovered += 1

    db.commit()

    return recovered
