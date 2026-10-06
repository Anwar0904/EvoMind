from __future__ import annotations

import uuid
from copy import deepcopy

from sqlalchemy.orm import Session

from backend.core.config import settings
from backend.evolution.llm_attribution import (
    build_llm_attribution,
)
from backend.evolution.records import (
    load_search_record,
)
from backend.evolution.storage import (
    LocalSearchStore,
)
from backend.services.evolution_runs import (
    get_evolution_run_for_project,
)


class AgentObservabilityError(RuntimeError):
    """Raised when recorded observability evidence is inconsistent."""


def _project_guidance(
    schedule: dict | None,
) -> dict | None:
    if schedule is None:
        return None

    inputs = schedule.get("inputs")

    if not isinstance(inputs, dict):
        raise AgentObservabilityError(
            "Recorded guidance schedule has invalid inputs."
        )

    return {
        "policy": schedule["policy"],
        "request_proposals": (
            schedule["request_proposals"]
        ),
        "max_proposals": schedule["max_proposals"],
        "reason": schedule["reason"],
        "measured_count": inputs.get(
            "measured_count"
        ),
        "parent_count": inputs.get(
            "parent_count"
        ),
        "remaining_evaluations": inputs.get(
            "remaining_evaluations"
        ),
        "remaining_calls": inputs.get(
            "remaining_calls"
        ),
        "evaluation_cap": schedule.get(
            "evaluation_cap"
        ),
        "reserved_descendant_evaluations": (
            schedule.get(
                "reserved_descendant_evaluations"
            )
        ),
    }


def _project_generation(
    generation: dict,
    *,
    default_feedback_format: str,
) -> dict:
    attempts = generation["llm_attempts"]

    proposed = sum(
        attempt["status"] == "proposed"
        for attempt in attempts
    )

    skipped = sum(
        attempt["status"] == "skipped_duplicate"
        for attempt in attempts
    )

    failed = sum(
        attempt["status"] == "failed"
        for attempt in attempts
    )

    llm_lineage = [
        event
        for event in generation["lineage"]
        if (
            event["operator"] == "llm"
            and event["status"] == "included"
        )
    ]

    return {
        "generation": generation["generation"],
        "feedback_format": generation.get(
            "llm_feedback_format",
            default_feedback_format,
        ),
        "guidance": _project_guidance(
            generation.get("guidance_schedule")
        ),
        "proposal_attempt_count": len(attempts),
        "proposed_count": proposed,
        "skipped_duplicate_count": skipped,
        "failed_count": failed,
        "admitted_count": len(llm_lineage),
        "new_evaluations": (
            generation["new_evaluations"]
        ),
        "total_evaluations": (
            generation["total_evaluations"]
        ),
    }


def get_search_agent_observability(
    db: Session,
    *,
    project_id: uuid.UUID,
    evolution_run_id: uuid.UUID,
) -> dict:
    run = get_evolution_run_for_project(
        db,
        project_id=project_id,
        evolution_run_id=evolution_run_id,
    )

    if run is None:
        raise LookupError(
            "Evolution run not found."
        )

    store = LocalSearchStore(
        settings.evolution_search_storage_path
    )

    try:
        record = load_search_record(
            str(run.search_id),
            store,
        )
    except FileNotFoundError as exc:
        raise LookupError(
            "Evolution search result is not available."
        ) from exc

    if (
        record["dataset_version_id"]
        != str(run.dataset_version_id)
        or record["evaluation_protocol_id"]
        != str(run.evaluation_protocol_id)
    ):
        raise AgentObservabilityError(
            "Stored search identity differs from "
            "the evolution run."
        )

    result = record["result"]

    attribution = build_llm_attribution(
        result
    )

    configuration = record["configuration"]

    scheduling_policy = configuration.get(
        "llm_scheduling",
        "legacy",
    )

    feedback_format = configuration.get(
        "llm_feedback_format",
        "legacy",
    )

    llm_enabled = bool(
        configuration.get(
            "llm_enabled",
            False,
        )
    )

    generations = [
        _project_generation(
            generation,
            default_feedback_format=feedback_format,
        )
        for generation in result["history"]
    ]

    limitations = list(
        attribution["limitations"]
    )

    limitations.extend(
        [
            (
                "This view exposes recorded agent activity "
                "and provenance, not private model reasoning."
            ),
            (
                "Provider-call telemetry is unavailable for "
                "ordinary platform search records unless a "
                "separately linked benchmark or study artifact "
                "records those calls."
            ),
            (
                "LLM ancestry records provenance and does not "
                "establish causal improvement."
            ),
        ]
    )

    return {
        "evolution_run_id": run.id,
        "search_id": run.search_id,
        "status": run.status,
        "llm_enabled": llm_enabled,
        "scheduling_policy": scheduling_policy,
        "feedback_format": feedback_format,
        "completed_generations": len(
            result["history"]
        ),
        "total_evaluations": (
            result["total_evaluations"]
        ),
        "generations": generations,
        "proposals": deepcopy(
            attribution["proposals"]
        ),
        "winner": deepcopy(
            attribution["winner"]
        ),
        "recorded_unique_evaluations": (
            attribution[
                "recorded_unique_evaluations"
            ]
        ),
        "evaluations_outside_completed_history": (
            attribution[
                "evaluations_outside_completed_history"
            ]
        ),
        "provider_telemetry_available": False,
        "limitations": limitations,
    }
