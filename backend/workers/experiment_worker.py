from __future__ import annotations

import time
from collections.abc import Callable

from sqlalchemy.orm import Session

from backend.database.session import SessionLocal
from backend.models.job import Job
from backend.services.jobs import (
    claim_next_job,
    mark_job_completed,
    mark_job_failed,
    recover_stale_jobs,
    retry_or_fail_job,
)
from backend.workers.errors import TerminalJobError

JobExecutor = Callable[[Session, Job], None]


def process_next_job(
    *,
    worker_id: str,
    executor: JobExecutor,
) -> bool:
    """
    Claim and process one platform job.

    Research execution is injected deliberately so the queue layer
    does not fabricate unresolved dataset/pipeline/evaluation inputs.
    """
    with SessionLocal() as db:
        job = claim_next_job(
            db,
            worker_id=worker_id,
        )

        if job is None:
            return False

        try:
            executor(db, job)

        except TerminalJobError as exc:
            mark_job_failed(
                db,
                job=job,
                error_message=str(exc),
            )
            return True

        except Exception as exc:
            retry_or_fail_job(
                db,
                job=job,
                error_message=(f"{type(exc).__name__}: {str(exc)}"),
            )
            return True

        mark_job_completed(
            db,
            job=job,
        )

        return True


def run_worker(
    *,
    worker_id: str,
    executor: JobExecutor,
    poll_interval_seconds: float = 2.0,
    stale_after_seconds: int = 300,
) -> None:
    if not isinstance(worker_id, str) or not worker_id.strip():
        raise ValueError("worker_id must be a nonempty string.")

    if (
        isinstance(poll_interval_seconds, bool)
        or not isinstance(
            poll_interval_seconds,
            (int, float),
        )
        or poll_interval_seconds <= 0
    ):
        raise ValueError("poll_interval_seconds must be positive.")

    while True:
        with SessionLocal() as db:
            recover_stale_jobs(
                db,
                stale_after_seconds=stale_after_seconds,
            )

        processed = process_next_job(
            worker_id=worker_id,
            executor=executor,
        )

        if not processed:
            time.sleep(poll_interval_seconds)
