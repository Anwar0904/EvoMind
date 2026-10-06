from datetime import datetime, timezone

import pytest
from sqlalchemy import delete

from backend.core.config import settings
from backend.database.session import SessionLocal
from backend.models.evolution_run import EvolutionRun
from backend.services.evolution_jobs import get_job_for_evolution_run
from evolution_helpers import create_balanced_configuration, create_balanced_run


@pytest.fixture(scope="module")
def evolution_configuration():
    return create_balanced_configuration()


@pytest.fixture
def evolution_artifacts(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "evolution_search_storage_path", str(tmp_path / "searches"))
    monkeypatch.setattr(settings, "evolution_checkpoint_storage_path", str(tmp_path / "checkpoints"))
    return tmp_path


@pytest.fixture
def evolution_run_factory(evolution_configuration):
    created = []

    def create(**controls):
        with SessionLocal() as db:
            run = create_balanced_run(db, evolution_configuration, **controls)
            created.append(run.id)
            job = get_job_for_evolution_run(db, evolution_run_id=run.id)
            # Give this test's jobs priority over previously queued development runs.
            job.available_at = datetime(1900, 1, 1, tzinfo=timezone.utc)
            db.commit()
            return run.id, job.id

    yield create
    with SessionLocal() as db:
        db.execute(delete(EvolutionRun).where(EvolutionRun.id.in_(created)))
        db.commit()
