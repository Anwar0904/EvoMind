import json
import uuid
from copy import deepcopy

import pytest

from backend.core.config import settings
from backend.database.session import SessionLocal
from backend.evolution.lineage import pipeline_id
from backend.evolution.llm_attribution import build_llm_attribution
from backend.evolution.records import build_search_record, save_search_record
from backend.evolution.storage import LocalSearchStore
from backend.integrations.sql_experiment_resolver import SQLExperimentResolver
from backend.models.evolution_run import EvolutionRun
from backend.schemas.agent_observability import SearchAgentObservabilityResponse
from backend.services.agent_observability import (
    AgentObservabilityError,
    get_search_agent_observability,
)
from tests import test_feedback_guidance_integration as guidance_fixture
from test_evolution_search_integration import completed_search  # noqa: F401


def project(db, run):
    projection = get_search_agent_observability(
        db, project_id=run.project_id, evolution_run_id=run.id,
    )
    SearchAgentObservabilityResponse.model_validate(projection)
    return projection


def test_real_mutation_only_record_has_no_invented_agent_activity(completed_search):
    run_id, record, root, _ = completed_search
    before = {path: path.read_bytes() for path in root.rglob("*.json")}
    with SessionLocal() as db:
        run = db.get(EvolutionRun, run_id)
        projection = project(db, run)
        assert projection["evolution_run_id"] == run.id
        assert projection["search_id"] == run.search_id
        assert projection["status"] == run.status
        assert projection["llm_enabled"] is False
        assert projection["scheduling_policy"] == "legacy"
        assert projection["feedback_format"] == "legacy"
        assert projection["proposals"] == []
        assert projection["provider_telemetry_available"] is False
        assert projection["completed_generations"] == len(record["result"]["history"])
        assert projection["total_evaluations"] == record["result"]["total_evaluations"]
        assert len(projection["generations"]) >= 1
        for generation, source in zip(projection["generations"], record["result"]["history"]):
            assert generation["guidance"] is None
            assert generation["feedback_format"] == "legacy"
            for field in ("proposal_attempt_count", "proposed_count", "skipped_duplicate_count", "failed_count", "admitted_count"):
                assert generation[field] == 0
            assert generation["new_evaluations"] == source["new_evaluations"]
            assert generation["total_evaluations"] == source["total_evaluations"]
        winner = projection["winner"]
        assert winner["pipeline_id"] == pipeline_id(record["result"]["best_pipeline"])
        assert winner["evaluation_recorded"] is True
        assert winner["llm_ancestor_proposal_ids"] == []
        assert winner["metrics"] == record["result"]["survivors"][0]["metrics"]
        assert projection["evaluations_outside_completed_history"] == 0
        assert projection["recorded_unique_evaluations"] == projection["total_evaluations"]
        assert any("not private model reasoning" in text for text in projection["limitations"])
        assert any("causal" in text for text in projection["limitations"])
        assert not db.dirty and not db.new and not db.deleted
    assert {path: path.read_bytes() for path in root.rglob("*.json")} == before


def synthetic_guided_record(db, run, *, feedback_format, failed=False):
    # Reuse the research fixture's deterministic fake provider and evaluations.
    # Bind its data/roles/reference to the exact persisted Day 10 configuration.
    owner = guidance_fixture.FeedbackGuidanceIntegrationTests()
    owner.setUp()
    resolver = SQLExperimentResolver(db, project_id=run.project_id, dataset_version_id=run.dataset_version_id)
    dataset = resolver.get_dataset(str(run.dataset_version_id))
    owner.X, owner.y = dataset.X, dataset.y
    owner.reference = resolver.get_pipeline(str(run.pipeline_version_id)).specification
    owner.proposal = deepcopy(owner.reference)
    owner.proposal["model"]["hyperparameters"]["C"] = 10.0
    owner.client.fail = failed
    evaluation = resolver.get_evaluation(str(run.evaluation_protocol_id))
    controls = {
        **run.configuration,
        "numeric_columns": dataset.numeric_columns,
        "categorical_columns": dataset.categorical_columns,
        "validation_fraction": evaluation.validation_fraction,
    }
    result = owner.search(**controls, llm_feedback_format=feedback_format)
    record = build_search_record(
        result, dataset_version_id=str(run.dataset_version_id),
        evaluation_protocol_id=str(run.evaluation_protocol_id),
        search_id=str(run.search_id), configuration={**controls, "llm_enabled": True},
    )
    save_search_record(record, LocalSearchStore(settings.evolution_search_storage_path))
    assert len(owner.provider_calls) == 1
    return record


@pytest.mark.parametrize("feedback_format", ["legacy", "compact"])
def test_validated_guided_record_projects_admission_descendants_and_winner(
    evolution_run_factory, evolution_artifacts, feedback_format,
):
    run_id, _ = evolution_run_factory(max_generations=3, max_evaluations=5)
    with SessionLocal() as db:
        run = db.get(EvolutionRun, run_id)
        record = synthetic_guided_record(db, run, feedback_format=feedback_format)
        before = {path: path.read_bytes() for path in evolution_artifacts.rglob("*.json")}
        projection = project(db, run)
        attribution = build_llm_attribution(record["result"])
        assert projection["llm_enabled"] is True
        assert projection["scheduling_policy"] == "after_measured_feedback"
        assert projection["feedback_format"] == feedback_format
        assert projection["provider_telemetry_available"] is False
        assert projection["proposals"] == attribution["proposals"]
        assert projection["winner"] == attribution["winner"]
        proposal = next(item for item in projection["proposals"] if item["admitted"])
        assert proposal["proposal_status"] == "proposed"
        assert proposal["evaluation_status"] == "completed"
        assert proposal["metrics"] is not None
        assert proposal["converged"] is True
        assert proposal["first_evaluated_generation"] == 2
        assert proposal["evaluation_predates_proposal"] is False
        assert projection["winner"]["pipeline_id"] in proposal["evaluated_descendant_ids"]
        assert proposal["pipeline_id"] in projection["winner"]["llm_ancestor_proposal_ids"]
        assert projection["winner"]["origin"]["operator"] == "mutation"
        for generation, source in zip(projection["generations"], record["result"]["history"]):
            schedule = source["guidance_schedule"]
            guidance = generation["guidance"]
            assert guidance["policy"] == schedule["policy"]
            for field in ("request_proposals", "max_proposals", "reason", "evaluation_cap", "reserved_descendant_evaluations"):
                assert guidance[field] == schedule[field]
            for field in ("measured_count", "parent_count", "remaining_evaluations", "remaining_calls"):
                assert guidance[field] == schedule["inputs"][field]
            assert generation["feedback_format"] == feedback_format
        activity = projection["generations"][1]
        assert activity["proposal_attempt_count"] == activity["proposed_count"] == activity["admitted_count"] == 1
        assert activity["skipped_duplicate_count"] == activity["failed_count"] == 0
        # Independent projections cannot mutate recorded evidence or later reads.
        projection["proposals"][0]["metrics"]["f1_macro"] = -1
        projection["winner"]["llm_ancestor_proposal_ids"].clear()
        fresh = project(db, run)
        assert fresh["proposals"] == attribution["proposals"]
        assert fresh["winner"] == attribution["winner"]
        assert set(fresh) == set(SearchAgentObservabilityResponse.model_fields)
        assert not db.dirty and not db.new and not db.deleted
    assert {path: path.read_bytes() for path in evolution_artifacts.rglob("*.json")} == before


def test_failed_proposal_preserves_error_type_without_fabricated_outcomes(
    evolution_run_factory, evolution_artifacts,
):
    run_id, _ = evolution_run_factory(max_generations=3, max_evaluations=5)
    with SessionLocal() as db:
        run = db.get(EvolutionRun, run_id)
        synthetic_guided_record(db, run, feedback_format="compact", failed=True)
        projection = project(db, run)
        proposal = projection["proposals"][0]
        assert proposal["proposal_status"] == "failed"
        assert proposal["error_type"] == "RuntimeError"
        assert proposal["admitted"] is False
        assert proposal["pipeline_id"] is None
        assert proposal["evaluation_status"] == "not_recorded"
        assert proposal["first_evaluated_generation"] is None
        assert proposal["metrics"] is proposal["converged"] is None
        assert proposal["evaluated_descendant_ids"] == []
        assert projection["generations"][1]["failed_count"] == 1
        assert projection["generations"][1]["admitted_count"] == 0
        assert "Synthetic provider failure" not in json.dumps(projection, default=str)
        assert projection["provider_telemetry_available"] is False


def test_missing_run_is_not_found():
    with SessionLocal() as db:
        with pytest.raises(LookupError, match="Evolution run not found"):
            get_search_agent_observability(db, project_id=uuid.uuid4(), evolution_run_id=uuid.uuid4())


def test_cross_project_lookup_is_not_found(completed_search):
    run_id, _, _, _ = completed_search
    with SessionLocal() as db:
        with pytest.raises(LookupError, match="Evolution run not found"):
            get_search_agent_observability(db, project_id=uuid.uuid4(), evolution_run_id=run_id)


def test_missing_terminal_record_is_not_available(evolution_run_factory, evolution_artifacts):
    run_id, _ = evolution_run_factory()
    with SessionLocal() as db:
        with pytest.raises(LookupError, match="Evolution search result is not available"):
            project(db, db.get(EvolutionRun, run_id))


@pytest.mark.parametrize("field", ["dataset_version_id", "evaluation_protocol_id"])
def test_mismatched_record_identity_is_rejected(completed_search, tmp_path, monkeypatch, field):
    run_id, record, _, _ = completed_search
    changed = deepcopy(record)
    changed[field] = str(uuid.uuid4())
    store = LocalSearchStore(tmp_path / "identity")
    save_search_record(changed, store)
    monkeypatch.setattr(settings, "evolution_search_storage_path", str(store.root))
    with SessionLocal() as db:
        with pytest.raises(AgentObservabilityError, match="Stored search identity differs"):
            project(db, db.get(EvolutionRun, run_id))


@pytest.mark.parametrize("damage", ["schema", "accounting"])
def test_malformed_artifact_fails_research_validation(completed_search, tmp_path, monkeypatch, damage):
    run_id, record, _, _ = completed_search
    changed = deepcopy(record)
    if damage == "schema":
        del changed["result"]["survivors"]
    else:
        changed["result"]["total_evaluations"] += 1
    store = LocalSearchStore(tmp_path / "malformed")
    # Deliberately malformed isolated test artifact; valid publication rejects it.
    (store.root / f'{record["search_id"]}.json').write_text(json.dumps(changed))
    monkeypatch.setattr(settings, "evolution_search_storage_path", str(store.root))
    with SessionLocal() as db:
        with pytest.raises(ValueError):
            project(db, db.get(EvolutionRun, run_id))
