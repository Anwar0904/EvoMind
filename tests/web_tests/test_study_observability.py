import json
from copy import deepcopy

import pytest

from backend.core.config import settings
from backend.evaluation.study_ledger import StudyLedger
from backend.evaluation.study_reporting import build_study_report
from backend.schemas.study_observability import LLMGuidanceStudyObservabilityResponse
from backend.services import study_observability
from backend.services.study_observability import (
    StudyObservabilityInvalid,
    StudyObservabilityUnavailable,
    get_llm_guidance_study_observability,
)
from tests import test_study_case_reporting as research_fixture


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")


@pytest.fixture
def study_evidence(tmp_path, monkeypatch):
    root = tmp_path / "study"
    runtime = {
        "configuration": {
            "provider": "ollama", "model_requested": "qwen2.5:3b",
            "timeout_seconds": 30.0, "schema_enforcement": "ollama_native_format",
            "api_key": "PRIVATE_CREDENTIAL", "base_url": "PRIVATE_PROVIDER_URL",
        },
        "model_identity": {"status": "available", "model_name": "qwen2.5:3b", "digest": "a" * 64},
        "code": {"checkout_path": "PRIVATE_CHECKOUT_PATH"},
    }
    ledger = StudyLedger.create(root, {
        "schema_version": "1.0", "study_id": "web-study-fixture",
        "configuration": {"provider_runtime": runtime, "benchmark_controls": {
            "seeds": [101, 103], "max_evaluations": 2, "max_llm_calls": 2,
        }},
        "batches": [{"key": name, "fits": 12, "calls": 4} for name in ("iris", "wine")],
        "total_fit_cap": 24, "total_call_cap": 8,
    })
    owner = research_fixture.StudyCaseReportingTests()
    owner.setUp()

    def case(dataset="iris", seed=101):
        result = owner.fixture()
        result.update(dataset=dataset, joint_seed=seed)
        result["llm"]["actual_model_calls"] = 2
        result["llm"]["calls"].append({
            "model_called": True, "status": "failed_or_rejected",
            "duration_seconds": 3.0, "rejection_reason": "request_schema_violation",
        })
        result["llm"]["calls"][0].update(
            prompt="PRIVATE_PROMPT", response="PRIVATE_RESPONSE", api_key="PRIVATE_CREDENTIAL",
        )
        return result

    claim = ledger.reserve("iris")
    destination = root / "results" / claim["reservation_id"]
    cases = [case(seed=seed) for seed in (101, 103)]
    for entry in cases:
        save(destination / f"iris-seed-{entry['joint_seed']}.json", entry)
    save(destination / "summary.json", {
        "cases": cases, "actual_fit_evaluations": 12, "actual_model_calls": 4,
    })
    ledger.record_outcome(claim, status="completed", actual_fits=12, actual_calls=4, evidence={
        "path": str(destination), "prompt": "PRIVATE_PROMPT", "response": "PRIVATE_RESPONSE",
        "api_key": "PRIVATE_CREDENTIAL",
    })
    monkeypatch.setattr(settings, "llm_guidance_study_root", str(root))
    return root, ledger, destination, case


def test_valid_study_preserves_evidence_and_excludes_raw_fields(study_evidence):
    root, _, _, _ = study_evidence
    report = build_study_report(root)
    projection = get_llm_guidance_study_observability()
    LLMGuidanceStudyObservabilityResponse.model_validate(projection)
    assert projection["study_id"] == report["study_id"]
    assert projection["schema_version"] == report["schema_version"]
    assert projection["runtime"] == {
        "provider": "ollama", "model_requested": "qwen2.5:3b", "model_identity_status": "available",
        "model_name": "qwen2.5:3b", "model_digest": "a" * 64,
        "timeout_seconds": 30.0, "schema_enforcement": "ollama_native_format",
    }
    assert projection["resources"] == {key: report[key] for key in projection["resources"]}
    for projected, source in zip(projection["cases"], [row["report"] for row in report["cases"] if row["report"]]):
        for field in ("scores", "comparisons", "actual_fits", "actual_provider_calls", "recorded_provider_seconds", "provider_status_counts", "rejection_reason_counts", "proposal_counts", "limitations"):
            assert projected[field] == source[field]
        assert projected["winner_pipeline_id"] == source["attribution"]["winner"]["pipeline_id"]
        assert projected["winner_llm_ancestor_proposal_ids"] == source["attribution"]["winner"]["llm_ancestor_proposal_ids"]
        assert projected["winner_llm_ancestor_proposal_ids"]
        assert projected["actual_provider_calls"] == 2
        assert projected["recorded_provider_seconds"] == 5.5
        assert projected["rejection_reason_counts"] == {"request_schema_violation": 1}
        assert projected["proposal_counts"]["admitted_completed"] == 1
    assert projection["limitations"] == report["limitations"]
    text = json.dumps(projection)
    for excluded in ("prompt", "response", "api_key", "PRIVATE_", str(root), "outcome_evidence", "paired_deltas"):
        assert excluded not in text


def test_missing_cases_remain_in_accounting_and_comparisons(study_evidence):
    projection = get_llm_guidance_study_observability()
    assert len(projection["cases"]) == 2
    assert all(case["dataset"] == "iris" for case in projection["cases"])
    missing = projection["batches"][1]
    assert missing["dataset"] == "wine"
    assert missing["status"] == "not_started"
    assert missing["planned_cases"] == missing["missing_cases"] == 2
    assert missing["saved_cases"] == 0
    for summary in projection["summaries"][2:]:
        assert summary["paired_runs"] == 0
        assert summary["excluded_runs"] == 2
        assert summary["mean_llm_minus_baseline"] is None
        assert summary["excluded_reason_counts"] == {"case_not_recorded": 2}


@pytest.mark.parametrize("status", ["reserved_without_outcome", "failed", "inconclusive"])
def test_partial_study_preserves_literal_status_and_unknown_usage(study_evidence, status):
    root, ledger, _, case = study_evidence
    claim = ledger.reserve("wine")
    save(root / "results" / claim["reservation_id"] / "wine-seed-101.json", case("wine"))
    if status != "reserved_without_outcome":
        ledger.record_outcome(claim, status=status)
    projection = get_llm_guidance_study_observability()
    assert projection["batches"][1]["status"] == status
    assert projection["batches"][1]["saved_cases"] == projection["batches"][1]["missing_cases"] == 1
    assert projection["resources"] == {
        "reserved_fits": 24, "actual_fits": None, "recorded_case_fits": 18,
        "reserved_calls": 8, "actual_calls": None, "recorded_case_calls": 6,
    }
    assert len(projection["cases"]) == 3


def test_projection_is_read_only_and_independent(study_evidence, monkeypatch):
    root, _, _, _ = study_evidence
    before = {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}
    from backend.integrations import evolution_search
    from backend.ai.ollama import OllamaClient

    def unexpected(*args, **kwargs):
        pytest.fail("Study observability must not generate proposals or fit models.")

    monkeypatch.setattr(evolution_search, "run_population_search", unexpected)
    monkeypatch.setattr(OllamaClient, "generate", unexpected)
    first = get_llm_guidance_study_observability()
    original = deepcopy(first)
    first["cases"][0]["scores"]["random"] = 0
    first["cases"][0]["winner_llm_ancestor_proposal_ids"].clear()
    assert get_llm_guidance_study_observability() == original
    assert {path: path.read_bytes() for path in root.rglob("*") if path.is_file()} == before


def test_missing_manifest_is_unavailable(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "llm_guidance_study_root", str(tmp_path / "absent"))
    with pytest.raises(StudyObservabilityUnavailable):
        get_llm_guidance_study_observability()
    assert not (tmp_path / "absent").exists()


@pytest.mark.parametrize("damage", ["json", "identity", "accounting", "unexpected", "summary", "runtime"])
def test_invalid_artifacts_fail_projection(study_evidence, damage):
    root, _, destination, case = study_evidence
    if damage == "json":
        (root / "manifest.json").write_text("invalid json")
    elif damage == "identity":
        save(destination / "iris-seed-101.json", case(seed=999))
    elif damage == "accounting":
        summary = json.loads((destination / "summary.json").read_text())
        summary["actual_model_calls"] += 1
        save(destination / "summary.json", summary)
    elif damage == "unexpected":
        save(destination / "unexpected.json", {})
    elif damage == "summary":
        (destination / "summary.json").unlink()
    else:
        # An unclaimed valid ledger isolates projection validation from claim hashes.
        path = root / "manifest.json"
        manifest = json.loads(path.read_text())
        manifest["configuration"]["provider_runtime"] = []
        for artifact in root.glob("*.reservation.json"):
            artifact.unlink()
        for artifact in root.glob("*.outcome.json"):
            artifact.unlink()
        save(path, manifest)
    with pytest.raises(StudyObservabilityInvalid):
        get_llm_guidance_study_observability()


def test_manifest_runtime_cannot_change_after_reporting(study_evidence, monkeypatch):
    root, _, _, _ = study_evidence

    def changed_report(path):
        report = build_study_report(path)
        manifest = json.loads((root / "manifest.json").read_text())
        manifest["configuration"]["provider_runtime"]["configuration"]["model_requested"] = "changed"
        save(root / "manifest.json", manifest)
        return report

    monkeypatch.setattr(study_observability, "build_study_report", changed_report)
    with pytest.raises(StudyObservabilityInvalid):
        get_llm_guidance_study_observability()


def test_provider_runtime_may_be_unrecorded_or_unicode(study_evidence):
    root, _, _, _ = study_evidence
    manifest = json.loads((root / "manifest.json").read_text())
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(settings, "llm_guidance_study_root", str(root / "unstarted"))
        manifest["configuration"]["provider_runtime"]["configuration"]["model_requested"] = "模型"
        StudyLedger.create(root / "unstarted", manifest)
        assert get_llm_guidance_study_observability()["runtime"]["model_requested"] == "模型"
    manifest["configuration"].pop("provider_runtime")
    StudyLedger.create(root / "no-runtime", manifest)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(settings, "llm_guidance_study_root", str(root / "no-runtime"))
        assert all(value is None for value in get_llm_guidance_study_observability()["runtime"].values())
