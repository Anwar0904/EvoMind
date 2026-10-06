from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from threading import Barrier

import pytest
from sqlalchemy import event, select

from backend.database.session import SessionLocal
from backend.models.evolution_job import EvolutionJob
from backend.models.evolution_run import EvolutionRun
from backend.services.evolution_jobs import (
    claim_next_evolution_job,
    get_job_for_evolution_run,
    mark_evolution_job_completed,
    recover_stale_evolution_jobs,
    retry_or_fail_evolution_job,
)


def set_progress(run):
    run.completed_generations = 1
    run.total_evaluations = 4
    run.best_f1_macro = 0.8
    run.best_pipeline_id = "a" * 64


def assert_progress(run):
    assert run.completed_generations == 1
    assert run.total_evaluations == 4
    assert run.best_f1_macro == 0.8
    assert run.best_pipeline_id == "a" * 64


def test_claim_and_completion_synchronize_lifecycle(evolution_run_factory):
    run_id, job_id = evolution_run_factory()
    with SessionLocal() as db:
        job = claim_next_evolution_job(db, worker_id=" test-worker ")
        assert job.id == job_id
        assert job.status == "processing"
        assert job.attempt_count == 1
        assert job.worker_id == "test-worker"
        assert job.locked_at is not None
        run = db.get(EvolutionRun, run_id)
        assert run.status == "running"
        assert run.started_at is not None
        mark_evolution_job_completed(db, job=job)
        db.refresh(run)
        assert job.status == run.status == "completed"
        assert job.finished_at == run.finished_at
        assert job.finished_at is not None
        assert job.locked_at is None
        assert job.worker_id is None
        assert job.last_error is run.last_error is None
        assert get_job_for_evolution_run(db, evolution_run_id=run_id).id == job_id
        with pytest.raises(ValueError, match="processing"):
            mark_evolution_job_completed(db, job=job)


def test_retry_preserves_progress_and_initial_start_time(evolution_run_factory):
    run_id, job_id = evolution_run_factory()
    with SessionLocal() as db:
        job = claim_next_evolution_job(db, worker_id="first-worker")
        assert job.id == job_id
        run = db.get(EvolutionRun, run_id)
        started_at = run.started_at
        set_progress(run)
        db.commit()
        retry_or_fail_evolution_job(
            db, job=job, error_message=" temporary failure ", retry_delay_seconds=30
        )
        db.refresh(run)
        assert job.status == run.status == "queued"
        assert job.last_error == run.last_error == "temporary failure"
        assert job.available_at > datetime.now(timezone.utc)
        assert job.finished_at is run.finished_at is None
        assert job.locked_at is job.worker_id is None
        assert_progress(run)
        # Make the retry ready and preserve the original start timestamp.
        job.available_at = datetime(1900, 1, 1, tzinfo=timezone.utc)
        db.commit()
        claimed = claim_next_evolution_job(db, worker_id="second-worker")
        assert claimed.id == job_id
        assert claimed.attempt_count == 2
        db.refresh(run)
        assert run.started_at == started_at
        assert run.last_error is None
        assert_progress(run)


def test_final_attempt_fails_without_erasing_progress(evolution_run_factory):
    run_id, job_id = evolution_run_factory()
    with SessionLocal() as db:
        job = db.get(EvolutionJob, job_id)
        job.attempt_count = job.max_attempts - 1
        db.commit()
        job = claim_next_evolution_job(db, worker_id="last-worker")
        assert job.id == job_id
        run = db.get(EvolutionRun, run_id)
        set_progress(run)
        db.commit()
        retry_or_fail_evolution_job(db, job=job, error_message="last failure")
        db.refresh(run)
        assert job.status == run.status == "failed"
        assert job.attempt_count == job.max_attempts
        assert job.finished_at == run.finished_at
        assert job.last_error == run.last_error == "last failure"
        assert job.locked_at is job.worker_id is None
        assert_progress(run)


@pytest.mark.parametrize("final_attempt", [False, True])
def test_stale_recovery_preserves_progress(evolution_run_factory, final_attempt):
    run_id, job_id = evolution_run_factory()
    with SessionLocal() as db:
        job = claim_next_evolution_job(db, worker_id="lost-worker")
        assert job.id == job_id
        run = db.get(EvolutionRun, run_id)
        set_progress(run)
        job.locked_at = datetime.now(timezone.utc) - timedelta(seconds=4000)
        if final_attempt:
            job.attempt_count = job.max_attempts
        db.commit()
        assert recover_stale_evolution_jobs(db, stale_after_seconds=3900) >= 1
        db.refresh(job)
        db.refresh(run)
        expected = "failed" if final_attempt else "queued"
        assert job.status == run.status == expected
        assert job.locked_at is job.worker_id is None
        assert job.last_error == run.last_error
        assert bool(job.finished_at) == final_attempt
        assert bool(run.finished_at) == final_attempt
        assert_progress(run)


def test_healthy_processing_job_is_not_recovered(evolution_run_factory):
    run_id, job_id = evolution_run_factory()
    with SessionLocal() as db:
        job = claim_next_evolution_job(db, worker_id="healthy-worker")
        assert job.id == job_id
        recover_stale_evolution_jobs(db, stale_after_seconds=3900)
        db.refresh(job)
        assert job.status == "processing"
        assert db.get(EvolutionRun, run_id).status == "running"


def concurrent_claim(worker_id, barrier):
    with SessionLocal() as db:
        connection = db.connection()
        assert connection.dialect.name == "postgresql"

        def hold_lock(conn, cursor, statement, parameters, context, executemany):
            if "FOR UPDATE SKIP LOCKED" in statement:
                barrier.wait(timeout=10)

        event.listen(connection, "after_cursor_execute", hold_lock)
        try:
            job = claim_next_evolution_job(db, worker_id=worker_id)
        finally:
            event.remove(connection, "after_cursor_execute", hold_lock)
        return None if job is None else job.id


def test_skip_locked_workers_claim_distinct_jobs(evolution_run_factory):
    pairs = [evolution_run_factory(), evolution_run_factory()]
    barrier = Barrier(2)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(concurrent_claim, f"worker-{index}", barrier) for index in range(2)]
        claimed = [future.result(timeout=15) for future in futures]
    assert set(claimed) == {job_id for _, job_id in pairs}
    assert len(set(claimed)) == 2
    with SessionLocal() as db:
        for run_id, job_id in pairs:
            job = db.get(EvolutionJob, job_id)
            assert job.attempt_count == 1
            assert job.status == "processing"
            assert db.get(EvolutionRun, run_id).status == "running"


def test_skip_locked_cannot_claim_one_job_twice(evolution_run_factory):
    _, job_id = evolution_run_factory()
    barrier = Barrier(2)
    with SessionLocal() as isolation:
        # Skip unrelated development jobs without changing their persisted state.
        list(isolation.scalars(select(EvolutionJob).where(
            EvolutionJob.id != job_id,
            EvolutionJob.status == "queued",
        ).with_for_update()))
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(concurrent_claim, f"single-{index}", barrier) for index in range(2)]
            claimed = [future.result(timeout=15) for future in futures]
    assert claimed.count(job_id) == 1
    assert claimed.count(None) == 1
    assert len([item for item in claimed if item is not None]) == len(set(item for item in claimed if item is not None))
    with SessionLocal() as db:
        assert db.get(EvolutionJob, job_id).attempt_count == 1
