import uuid
from datetime import datetime, timedelta, timezone

from sqlalchemy import select
from backend.database.session import SessionLocal
from backend.models.experiment import Experiment
from backend.models.job import Job

from backend.services.jobs import (
    claim_next_job,
    mark_job_completed,
    recover_stale_jobs,
    retry_or_fail_job,
)


def create_test_experiment(
    db,
) -> Experiment:
    experiment = Experiment(
        id=uuid.uuid4(),
        project_id=uuid.uuid4(),
        dataset_version_id=uuid.uuid4(),
        run_id=uuid.uuid4(),
        pipeline_version_id=uuid.uuid4(),
        evaluation_protocol_id=uuid.uuid4(),
        schema_version="1.0",
        random_seed=42,
        resource_limits={
            "timeout_seconds": 120,
            "memory_limit_mb": 512,
            "cpu_threads": 1,
        },
        parent_experiment_ids=[],
        generation=0,
        retry_of_experiment_id=None,
        status="queued",
    )

    return experiment


def test_claim_next_job_changes_state():
    with SessionLocal() as db:
        # Use an existing valid experiment because jobs have
        # a real foreign-key relationship.
        experiment = db.scalar(
            select(Experiment).order_by(Experiment.created_at.desc())
        )

        assert experiment is not None

        existing = db.scalar(select(Job).where(Job.experiment_id == experiment.id))

        if existing is not None:
            db.delete(existing)
            db.commit()

        job = Job(
            experiment_id=experiment.id,
            status="queued",
            # Prioritize this test job over jobs left by API tests.
            available_at=datetime(1970, 1, 1, tzinfo=timezone.utc),
            job_type="run_experiment",
            attempt_count=0,
            max_attempts=3,
        )

        db.add(job)
        db.commit()

        claimed = claim_next_job(
            db,
            worker_id="test-worker-1",
        )

        assert claimed is not None
        assert claimed.id == job.id
        assert claimed.status == "processing"
        assert claimed.worker_id == "test-worker-1"
        assert claimed.attempt_count == 1
        assert claimed.locked_at is not None

        db.refresh(experiment)
        assert experiment.status == "running"
        assert experiment.started_at is not None

        completed = mark_job_completed(
            db,
            job=claimed,
        )

        assert completed.status == "completed"
        assert completed.finished_at is not None
        assert completed.worker_id is None
        assert completed.locked_at is None

        db.refresh(experiment)
        assert experiment.status == "completed"
        assert experiment.finished_at is not None


def test_failed_attempt_can_return_job_to_queue():
    with SessionLocal() as db:
        experiment = db.scalar(
            select(Experiment).order_by(Experiment.created_at.desc())
        )
        assert experiment is not None
        existing = db.scalar(select(Job).where(Job.experiment_id == experiment.id))
        if existing is not None:
            db.delete(existing)
            db.commit()

        experiment.status = "queued"
        experiment.started_at = None
        experiment.finished_at = None
        job = Job(
            experiment_id=experiment.id,
            status="queued",
            # Prioritize this test job over jobs left by API tests.
            available_at=datetime(1970, 1, 1, tzinfo=timezone.utc),
            job_type="run_experiment",
            attempt_count=0,
            max_attempts=3,
        )
        db.add(job)
        db.commit()

        claimed = claim_next_job(db, worker_id="retry-worker")
        assert claimed is not None
        assert claimed.id == job.id
        assert claimed.attempt_count == 1

        retried = retry_or_fail_job(
            db,
            job=claimed,
            error_message="Temporary execution failure",
            retry_delay_seconds=0,
        )
        assert retried.status == "queued"
        assert retried.attempt_count == 1
        assert retried.worker_id is None
        assert retried.locked_at is None
        assert retried.last_error == "Temporary execution failure"
        db.refresh(experiment)
        assert experiment.status == "queued"


def test_last_attempt_marks_job_and_experiment_failed():
    with SessionLocal() as db:
        experiment = db.scalar(
            select(Experiment).order_by(Experiment.created_at.desc())
        )
        assert experiment is not None
        existing = db.scalar(select(Job).where(Job.experiment_id == experiment.id))
        if existing is not None:
            db.delete(existing)
            db.commit()

        experiment.status = "queued"
        experiment.finished_at = None
        job = Job(
            experiment_id=experiment.id,
            status="queued",
            # Prioritize this test job over jobs left by API tests.
            available_at=datetime(1970, 1, 1, tzinfo=timezone.utc),
            job_type="run_experiment",
            attempt_count=2,
            max_attempts=3,
        )
        db.add(job)
        db.commit()

        claimed = claim_next_job(db, worker_id="last-attempt-worker")
        assert claimed is not None
        assert claimed.id == job.id
        assert claimed.attempt_count == 3

        failed = retry_or_fail_job(
            db,
            job=claimed,
            error_message="Final execution failure",
            retry_delay_seconds=0,
        )
        assert failed.status == "failed"
        assert failed.attempt_count == 3
        assert failed.finished_at is not None
        assert failed.worker_id is None
        assert failed.locked_at is None
        assert failed.last_error == "Final execution failure"

        db.refresh(experiment)
        assert experiment.status == "failed"
        assert experiment.finished_at is not None
        assert experiment.finished_at == failed.finished_at


def test_stale_processing_job_returns_to_queue():
    with SessionLocal() as db:
        experiment = db.scalar(
            select(Experiment).order_by(
                Experiment.created_at.desc()
            )
        )

        assert experiment is not None

        existing = db.scalar(
            select(Job).where(
                Job.experiment_id == experiment.id
            )
        )

        if existing is not None:
            db.delete(existing)
            db.commit()

        experiment.status = "running"
        experiment.finished_at = None

        job = Job(
            experiment_id=experiment.id,
            status="processing",
            job_type="run_experiment",
            attempt_count=1,
            max_attempts=3,
            worker_id="crashed-worker",
            locked_at=(
                datetime.now(timezone.utc)
                - timedelta(minutes=10)
            ),
        )

        db.add(job)
        db.commit()

        recovered = recover_stale_jobs(
            db,
            stale_after_seconds=60,
        )

        assert recovered >= 1

        db.refresh(job)
        db.refresh(experiment)

        assert job.status == "queued"
        assert job.worker_id is None
        assert job.locked_at is None

        assert experiment.status == "queued"
