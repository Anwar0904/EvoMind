from backend.evolution.llm_feedback import NoveltyConstrainedClient
from math import isfinite
from time import perf_counter
import json
from copy import deepcopy

from backend.ai.interfaces import LLMClient
from backend.ai.proposals import propose_pipeline
from backend.ml.validation import validate_pipeline


def generate_llm_offspring(
    client: LLMClient,
    parents: list[dict],
    objective: str,
    *,
    deadline_at: float | None = None,
    excluded_pipelines: list[dict] | None = None,
    max_attempts: int | None = None,
    feedback_format: str = "legacy",
) -> dict:
    """Request one LLM offspring per parent and record each attempt."""
    if (
        not isinstance(feedback_format, str)
        or feedback_format not in {"legacy", "compact"}
    ):
        raise ValueError("Unknown LLM feedback format.")
    if max_attempts is not None and (
        type(max_attempts) is not int or max_attempts < 1
    ):
        raise ValueError("max_attempts must be a positive integer or None.")
    if not parents:
        raise ValueError("At least one parent is required.")
    if not isinstance(objective, str) or not objective.strip():
        raise ValueError("An objective is required.")
    for parent in parents:
        if validate_pipeline(parent):
            raise ValueError("A parent pipeline is invalid.")

    if deadline_at is not None and (
        isinstance(deadline_at, bool)
        or not isinstance(deadline_at, (int, float))
        or not isfinite(deadline_at)
    ):
        raise ValueError("deadline_at must be a finite number.")

    excluded = [] if excluded_pipelines is None else deepcopy(excluded_pipelines)
    if (
        not isinstance(excluded, list)
        or any(validate_pipeline(pipeline) for pipeline in excluded)
    ):
        raise ValueError("Excluded pipelines must be a list of valid pipelines.")
    known = deepcopy(excluded) + deepcopy(parents)
    seen = {
        json.dumps(pipeline, sort_keys=True, allow_nan=False)
        for pipeline in known
    }
    candidates = []
    attempts = []

    budget_exhausted = False
    for index, parent in enumerate(parents):
        if max_attempts is not None and len(attempts) >= max_attempts:
            break
        remaining_calls = getattr(client, "remaining_calls", None)
        if type(remaining_calls) is int and remaining_calls <= 0:
            budget_exhausted = True
            break
        proposal_options = {}
        if deadline_at is not None:
            remaining = deadline_at - perf_counter()
            if remaining <= 0:
                break
            proposal_options["timeout_seconds"] = remaining

        try:
            candidate = propose_pipeline(
                NoveltyConstrainedClient(
                    client, known, feedback_format=feedback_format,
                ),
                parent, objective, **proposal_options
            )
            key = json.dumps(candidate, sort_keys=True, allow_nan=False)
        except Exception as exc:
            attempts.append({
                "parent_index": index,
                "status": "failed",
                "error_type": type(exc).__name__,
                "message": str(exc)[:500],
            })
            continue

        if key in seen:
            status = "skipped_duplicate"
        else:
            seen.add(key)
            candidates.append(deepcopy(candidate))
            known.append(deepcopy(candidate))
            status = "proposed"

        attempts.append({
            "parent_index": index,
            "status": status,
            "pipeline": deepcopy(candidate),
        })

    result = {"candidates": candidates, "attempts": attempts}
    if max_attempts is not None:
        result["unattempted_count"] = len(parents) - len(attempts)
    if budget_exhausted:
        result["call_budget_exhausted"] = True
        result["unattempted_count"] = len(parents) - len(attempts)
    if deadline_at is not None:
        result["unattempted_count"] = len(parents) - len(attempts)
        result["deadline_exhausted"] = perf_counter() >= deadline_at
    return result
