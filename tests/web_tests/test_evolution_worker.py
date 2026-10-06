from datetime import datetime, timezone

import pytest
from sqlalchemy import text

from backend.database.session import SessionLocal
from backend.models.evolution_job import EvolutionJob
from backend.models.evolution_run import EvolutionRun
from backend.workers.errors import TerminalJobError
from backend.workers.evolution_worker import process_next_evolution_job


def successful_executor(db, job):
    return None


def temporary_failure(db, job):
    raise RuntimeError("temporary failure")


def terminal_failure(db, job):
    raise TerminalJobError("terminal evolution failure")


@pytest.mark.parametrize("executor,expected,error", [
    (successful_executor, "completed", None),
    (temporary_failure, "queued", "RuntimeError: temporary failure"),
    (terminal_failure, "failed", "TerminalJobError: terminal evolution failure"),
])
def test_worker_executor_outcomes(evolution_run_factory, executor, expected, error):
    run_id, job_id = evolution_run_factory()
    def checked_executor(db, job):
        assert job.id == job_id
        assert job.status == "processing"
        assert db.get(EvolutionRun, run_id).status == "running"
        executor(db, job)
    assert process_next_evolution_job(worker_id="test-worker", executor=checked_executor)
    with SessionLocal() as db:
        job = db.get(EvolutionJob, job_id)
        run = db.get(EvolutionRun, run_id)
        assert job.status == run.status == expected
        assert job.last_error == run.last_error == error
        assert job.attempt_count == 1
        assert job.locked_at is job.worker_id is None
        assert run.started_at is not None
        assert bool(run.finished_at) == (expected != "queued")


def test_temporary_failure_retries_until_max_attempts(evolution_run_factory):
    run_id, job_id = evolution_run_factory()
    for attempt in range(1, 4):
        with SessionLocal() as db:
            job = db.get(EvolutionJob, job_id)
            job.available_at = datetime(1900, 1, 1, tzinfo=timezone.utc)
            db.commit()
        assert process_next_evolution_job(worker_id="retry-worker", executor=temporary_failure)
        with SessionLocal() as db:
            job = db.get(EvolutionJob, job_id)
            run = db.get(EvolutionRun, run_id)
            assert job.attempt_count == attempt
            assert job.status == run.status == ("failed" if attempt == 3 else "queued")


def test_failed_database_transaction_can_be_retried(evolution_run_factory):
    run_id, job_id = evolution_run_factory()
    def database_failure(db, job):
        db.execute(text("SELECT 1 / 0"))
    assert process_next_evolution_job(worker_id="db-failure-worker", executor=database_failure)
    with SessionLocal() as db:
        job = db.get(EvolutionJob, job_id)
        assert job.status == "queued"
        assert "division by zero" in job.last_error
        assert db.get(EvolutionRun, run_id).status == "queued"


def test_entrypoint_rejects_unsafe_stale_threshold(monkeypatch):
    from backend.core.config import settings
    from scripts.run_evolution_worker import main
    monkeypatch.setattr(settings, "evolution_worker_stale_after_seconds", 3600)
    with pytest.raises(RuntimeError, match="must exceed"):
        main()
