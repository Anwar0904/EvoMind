from __future__ import annotations

from typing import Any

from pydantic import BaseModel


class StudyResourceAccountingResponse(BaseModel):
    reserved_fits: int
    actual_fits: int | None
    recorded_case_fits: int
    reserved_calls: int
    actual_calls: int | None
    recorded_case_calls: int


class StudyBatchResponse(BaseModel):
    dataset: str
    status: str
    planned_cases: int
    saved_cases: int
    missing_cases: int
    reserved_fits: int
    reserved_calls: int
    actual_fits: int | None
    actual_calls: int | None
    recorded_case_fits: int
    recorded_case_calls: int


class StudyProviderSummaryResponse(BaseModel):
    actual_provider_calls: int
    recorded_provider_seconds: float
    provider_status_counts: dict[str, int]
    rejection_reason_counts: dict[str, int]
    provider_response_metadata: list[dict[str, Any] | None]


class StudyProposalSummaryResponse(BaseModel):
    attempts: int
    admitted: int
    admitted_completed: int
    admitted_failed: int
    admitted_without_recorded_evaluation: int
    admitted_completed_nonconverged: int


class StudyComparisonResponse(BaseModel):
    baseline: str
    usable: bool
    excluded_reason: str | None
    missing_strategies: list[str]
    llm_minus_baseline: float | None


class StudyCaseObservabilityResponse(BaseModel):
    dataset: str
    joint_seed: int
    scores: dict[str, float | None]
    comparisons: list[StudyComparisonResponse]
    actual_fits: int
    actual_provider_calls: int
    recorded_provider_seconds: float
    provider_status_counts: dict[str, int]
    rejection_reason_counts: dict[str, int]
    proposal_counts: StudyProposalSummaryResponse
    winner_pipeline_id: str | None
    winner_llm_ancestor_proposal_ids: list[str]
    limitations: list[str]


class StudyComparisonSummaryResponse(BaseModel):
    dataset: str
    baseline: str
    planned_runs: int
    paired_runs: int
    excluded_runs: int
    excluded_reason_counts: dict[str, int]
    mean_llm_minus_baseline: float | None
    sample_std_delta: float | None
    llm_wins: int
    baseline_wins: int
    ties: int
    practical_reference: float


class StudyRuntimeResponse(BaseModel):
    provider: str | None
    model_requested: str | None
    model_identity_status: str | None
    model_name: str | None
    model_digest: str | None
    timeout_seconds: float | None
    schema_enforcement: str | None


class LLMGuidanceStudyObservabilityResponse(BaseModel):
    schema_version: str
    study_id: str
    runtime: StudyRuntimeResponse
    resources: StudyResourceAccountingResponse
    batches: list[StudyBatchResponse]
    cases: list[StudyCaseObservabilityResponse]
    summaries: list[StudyComparisonSummaryResponse]
    limitations: list[str]
