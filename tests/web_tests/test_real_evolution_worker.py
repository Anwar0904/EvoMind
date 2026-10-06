from datetime import datetime, timezone

import pytest

from backend.core.config import settings
from backend.database.session import SessionLocal
from backend.evolution.checkpoint_storage import LocalCheckpointStore
from backend.evolution.records import load_search_record
from backend.evolution.storage import LocalSearchStore
from backend.integrations import evolution_search
from backend.models.evolution_job import EvolutionJob
from backend.models.evolution_run import EvolutionRun
from backend.workers.evolution_worker import process_next_evolution_job
from backend.workers.research_evolution_executor import execute_research_evolution_job


def assert_completed(run_id, job_id):
    with SessionLocal() as db:
        run = db.get(EvolutionRun, run_id)
        job = db.get(EvolutionJob, job_id)
        assert job.status == run.status == "completed"
        assert job.finished_at == run.finished_at
        assert run.started_at is not None
        assert job.last_error is run.last_error is None
        assert 1 <= run.completed_generations <= run.configuration["max_generations"]
        assert 1 <= run.total_evaluations <= run.configuration["max_evaluations"]
        assert 0 <= run.best_f1_macro <= 1
        assert run.best_pipeline_id is not None
        assert run.stop_reason in {"max_generations", "max_evaluations", "search_timeout"}
        record = load_search_record(str(run.search_id), LocalSearchStore(settings.evolution_search_storage_path))
        assert record["search_id"] == str(run.search_id)
        assert record["dataset_version_id"] == str(run.dataset_version_id)
        assert record["result"]["total_evaluations"] == run.total_evaluations
        checkpoint = LocalCheckpointStore(settings.evolution_checkpoint_storage_path).latest(str(run.search_id))
        assert checkpoint["state"]["completed_generations"] == run.completed_generations
        return record


def test_real_worker_executes_search(evolution_run_factory, evolution_artifacts):
    run_id, job_id = evolution_run_factory()
    assert process_next_evolution_job(worker_id="real-evolution-worker", executor=execute_research_evolution_job)
    assert_completed(run_id, job_id)
    with SessionLocal() as db:
        assert db.get(EvolutionJob, job_id).attempt_count == 1


def test_worker_retry_resumes_partial_checkpoint(
    evolution_run_factory, evolution_artifacts, monkeypatch,
):
    run_id, job_id = evolution_run_factory(max_evaluations=8)
    persist = evolution_search._persist_checkpoint
    def interrupt_after_checkpoint(*args, **kwargs):
        persist(*args, **kwargs)
        raise RuntimeError("interrupted after committed generation")
    with monkeypatch.context() as patch:
        patch.setattr(evolution_search, "_persist_checkpoint", interrupt_after_checkpoint)
        assert process_next_evolution_job(worker_id="interrupted-worker", executor=execute_research_evolution_job)
    with SessionLocal() as db:
        run = db.get(EvolutionRun, run_id)
        job = db.get(EvolutionJob, job_id)
        assert run.status == job.status == "queued"
        assert run.completed_generations == 1
        assert run.best_f1_macro is not None
        store = LocalCheckpointStore(settings.evolution_checkpoint_storage_path)
        checkpoint = store.latest(str(run.search_id))
        assert checkpoint["state"]["completed_generations"] == 1
        first_path = evolution_artifacts / "checkpoints" / str(run.search_id) / "generation-000001.json"
        original_bytes = first_path.read_bytes()
        with pytest.raises(FileNotFoundError):
            LocalSearchStore(settings.evolution_search_storage_path).load(str(run.search_id))
        started_at = run.started_at
        job.available_at = datetime(1900, 1, 1, tzinfo=timezone.utc)
        db.commit()

    search = evolution_search.run_population_search
    resumed = []
    def observed_search(*args, **kwargs):
        resumed.append(kwargs["resume_checkpoint"])
        assert kwargs["resume_checkpoint"] == checkpoint
        return search(*args, **kwargs)
    monkeypatch.setattr(evolution_search, "run_population_search", observed_search)
    assert process_next_evolution_job(worker_id="resumed-worker", executor=execute_research_evolution_job)
    record = assert_completed(run_id, job_id)
    assert len(resumed) == 1
    assert record["result"]["total_evaluations"] >= checkpoint["state"]["total_evaluations"]
    assert record["result"]["history"][:1] == checkpoint["state"]["history"]
    assert len(record["result"]["history"]) == 2
    assert first_path.read_bytes() == original_bytes
    with SessionLocal() as db:
        assert db.get(EvolutionJob, job_id).attempt_count == 2
        assert db.get(EvolutionRun, run_id).started_at == started_at
