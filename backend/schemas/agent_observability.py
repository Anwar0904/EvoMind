from __future__ import annotations

import uuid

from pydantic import BaseModel


class GuidanceScheduleResponse(BaseModel):
    policy: str
    request_proposals: bool
    max_proposals: int
    reason: str

    measured_count: int | None = None
    parent_count: int | None = None

    remaining_evaluations: int | None = None
    remaining_calls: int | None = None

    evaluation_cap: int | None = None
    reserved_descendant_evaluations: int | None = None


class AgentProposalResponse(BaseModel):
    generation: int
    attempt_index: int
    parent_index: int

    proposal_status: str
    pipeline_id: str | None

    admitted: bool

    error_type: str | None

    evaluation_status: str
    first_evaluated_generation: int | None
    evaluation_predates_proposal: bool

    metrics: dict | None
    converged: bool | None

    evaluated_descendant_ids: list[str]


class GenerationAgentActivityResponse(BaseModel):
    generation: int

    feedback_format: str

    guidance: GuidanceScheduleResponse | None

    proposal_attempt_count: int
    proposed_count: int
    skipped_duplicate_count: int
    failed_count: int

    admitted_count: int

    new_evaluations: int
    total_evaluations: int


class WinnerAttributionResponse(BaseModel):
    pipeline_id: str | None
    origin: dict | None

    llm_ancestor_proposal_ids: list[str]

    metrics: dict | None
    evaluation_recorded: bool


class SearchAgentObservabilityResponse(BaseModel):
    evolution_run_id: uuid.UUID
    search_id: uuid.UUID

    status: str

    llm_enabled: bool
    scheduling_policy: str
    feedback_format: str

    completed_generations: int
    total_evaluations: int

    generations: list[
        GenerationAgentActivityResponse
    ]

    proposals: list[
        AgentProposalResponse
    ]

    winner: WinnerAttributionResponse

    recorded_unique_evaluations: int
    evaluations_outside_completed_history: int

    provider_telemetry_available: bool

    limitations: list[str]
