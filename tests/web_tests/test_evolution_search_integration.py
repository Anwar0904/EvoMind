import uuid
from copy import deepcopy

import pytest

from backend.core.config import settings
from backend.database.session import SessionLocal
from backend.evolution.checkpoint_storage import LocalCheckpointStore
from backend.evolution.lineage import pipeline_id
from backend.evolution.records import validate_search_record
from backend.evolution.storage import LocalSearchStore
from backend.integrations import evolution_search
from backend.integrations.evolution_search import (
    EvolutionIntegrationError,
    run_persisted_evolution_search,
)
from backend.models.evolution_run import EvolutionRun
from evolution_helpers import create_balanced_configuration, create_balanced_run


@pytest.fixture(scope="module")
def completed_search(tmp_path_factory):
    root = tmp_path_factory.mktemp("web-evolution")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(settings, "evolution_search_storage_path", str(root / "searches"))
        patch.setattr(settings, "evolution_checkpoint_storage_path", str(root / "checkpoints"))
        configuration = create_balanced_configuration()
        payload = configuration[2]
        with SessionLocal() as db:
            run = create_balanced_run(db, configuration)
            record = run_persisted_evolution_search(db, evolution_run_id=run.id)
            run_id = run.id
        yield run_id, record, root, payload


def test_real_evolution_persists_checkpoints_terminal_record_and_progress(completed_search):
    run_id, record, _, payload = completed_search
    validate_search_record(record)
    with SessionLocal() as db:
        run = db.get(EvolutionRun, run_id)
        assert record["search_id"] == str(run.search_id)
        assert record["dataset_version_id"] == str(run.dataset_version_id)
        assert record["evaluation_protocol_id"] == str(run.evaluation_protocol_id)
        configuration = record["configuration"]
        assert configuration["numeric_columns"] == payload["numeric_columns"]
        assert configuration["categorical_columns"] == payload["categorical_columns"]
        assert configuration["validation_fraction"] == payload["validation_fraction"]
        assert configuration["random_seed"] == run.random_seed
        assert configuration["llm_enabled"] is False
        assert configuration["search_space"]["reference_pipelines"][0] == payload["pipeline_specification"]
        for name, value in run.configuration.items():
            assert configuration[name] == value

        result = record["result"]
        assert result["history"]
        assert 1 <= result["total_evaluations"] <= run.configuration["max_evaluations"]
        assert result["stop_reason"] in {"max_generations", "max_evaluations", "search_timeout"}
        assert result["survivors"]
        assert result["best_pipeline"] == result["survivors"][0]["pipeline"]
        assert 1 <= run.completed_generations <= run.configuration["max_generations"]
        assert run.completed_generations == len(result["history"])
        assert run.total_evaluations == result["total_evaluations"]
        assert run.best_f1_macro == result["survivors"][0]["metrics"]["f1_macro"]
        assert 0 <= run.best_f1_macro <= 1
        assert run.best_pipeline_id == pipeline_id(result["best_pipeline"])
        assert run.stop_reason == result["stop_reason"]
        # Lifecycle orchestration belongs to Day 11C, not this adapter.
        assert run.status == "queued"

        store = LocalCheckpointStore(settings.evolution_checkpoint_storage_path)
        checkpoint = store.latest(str(run.search_id))
        assert checkpoint["state"]["completed_generations"] == run.completed_generations
        assert checkpoint["state"]["total_evaluations"] == run.total_evaluations
        for generation in result["history"]:
            saved = store.load(str(run.search_id), generation["generation"])
            assert saved["dataset_version_id"] == str(run.dataset_version_id)
            assert saved["evaluation_protocol_id"] == str(run.evaluation_protocol_id)
            assert saved["configuration"] == configuration
            assert saved["state"]["history"][-1] == generation
        assert LocalSearchStore(settings.evolution_search_storage_path).load(str(run.search_id)) == record


def test_terminal_reuse_skips_search_and_restores_database_progress(completed_search, monkeypatch):
    run_id, first, root, _ = completed_search
    before = {path: path.read_bytes() for path in root.rglob("*.json")}

    def unexpected_search(*args, **kwargs):
        pytest.fail("A persisted terminal search must not execute again.")

    monkeypatch.setattr(evolution_search, "run_population_search", unexpected_search)
    with SessionLocal() as db:
        run = db.get(EvolutionRun, run_id)
        run.completed_generations = 0
        run.total_evaluations = 0
        run.best_f1_macro = None
        run.best_pipeline_id = None
        run.stop_reason = None
        db.commit()
        second = run_persisted_evolution_search(db, evolution_run_id=run_id)
        assert second == first
        db.refresh(run)
        assert run.completed_generations == len(first["result"]["history"])
        assert run.total_evaluations == first["result"]["total_evaluations"]
        assert run.best_pipeline_id == pipeline_id(first["result"]["best_pipeline"])
        assert run.best_f1_macro == first["result"]["survivors"][0]["metrics"]["f1_macro"]
        assert run.stop_reason == first["result"]["stop_reason"]
    assert {path: path.read_bytes() for path in root.rglob("*.json")} == before


def test_existing_checkpoint_reuses_identical_state_and_rejects_changes(completed_search):
    run_id, _, root, _ = completed_search
    before = {path: path.read_bytes() for path in root.rglob("*.json")}
    with SessionLocal() as db:
        run = db.get(EvolutionRun, run_id)
        store = LocalCheckpointStore(settings.evolution_checkpoint_storage_path)
        checkpoint = store.latest(str(run.search_id))
        evolution_search._persist_checkpoint(
            db, run=run, state=deepcopy(checkpoint["state"]),
            configuration=checkpoint["configuration"], store=store,
        )
        assert run.completed_generations == checkpoint["state"]["completed_generations"]
        changed = deepcopy(checkpoint["state"])
        changed["duration_seconds"] += 1
        with pytest.raises(EvolutionIntegrationError, match="differs.*state"):
            evolution_search._persist_checkpoint(
                db, run=run, state=changed,
                configuration=checkpoint["configuration"], store=store,
            )
    assert {path: path.read_bytes() for path in root.rglob("*.json")} == before


def test_evolution_adapter_rejects_missing_run():
    with SessionLocal() as db:
        with pytest.raises(LookupError, match="Evolution run not found"):
            run_persisted_evolution_search(db, evolution_run_id=uuid.uuid4())


@pytest.mark.parametrize("mismatch", ["identity", "configuration"])
def test_checkpoint_resume_rejects_mismatched_context(
    completed_search, tmp_path, monkeypatch, mismatch,
):
    run_id, _, _, _ = completed_search
    with SessionLocal() as db:
        run = db.get(EvolutionRun, run_id)
        existing = LocalCheckpointStore(settings.evolution_checkpoint_storage_path).latest(str(run.search_id))
        checkpoint = deepcopy(existing)
        if mismatch == "identity":
            checkpoint["dataset_version_id"] = str(uuid.uuid4())
        else:
            checkpoint["configuration"]["random_seed"] += 1
        checkpoint_root = tmp_path / "checkpoints"
        LocalCheckpointStore(checkpoint_root).save(checkpoint)
        # Supply only a checkpoint, with no terminal artifact to short-circuit resume.
        monkeypatch.setattr(settings, "evolution_checkpoint_storage_path", str(checkpoint_root))
        monkeypatch.setattr(settings, "evolution_search_storage_path", str(tmp_path / "searches"))
        with pytest.raises(EvolutionIntegrationError, match=f"checkpoint {mismatch}"):
            run_persisted_evolution_search(db, evolution_run_id=run_id)
