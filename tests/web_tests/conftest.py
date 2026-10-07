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


@pytest.fixture(autouse=True)
def isolate_auth_rate_limits(tmp_path, monkeypatch):
    # A test's login attempts must not consume another test's deployment quota.
    monkeypatch.setattr(settings, "auth_rate_limit_path", str(tmp_path / "auth-limits.sqlite3"))


@pytest.fixture(scope="session", autouse=True)
def shared_fixture_auth_capacity(tmp_path_factory):
    # Module-scoped research fixtures create many accounts before per-test
    # isolation starts. Give fixture setup its own generous quota; limiter
    # enforcement tests explicitly set small limits and exercise 429 behavior.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(settings, "auth_rate_limit_path", str(tmp_path_factory.mktemp("auth-setup") / "limits.sqlite3"))
        patch.setattr(settings, "auth_login_limit", 1000)
        patch.setattr(settings, "auth_register_limit", 1000)
        yield
