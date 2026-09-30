import json
from copy import deepcopy

from backend.ai.interfaces import LLMClient
from backend.ai.proposals import propose_pipeline
from backend.ml.validation import validate_pipeline


def generate_llm_offspring(
    client: LLMClient,
    parents: list[dict],
    objective: str,
) -> dict:
    """Request one LLM offspring per parent and record each attempt."""
    if not parents:
        raise ValueError("At least one parent is required.")
    if not isinstance(objective, str) or not objective.strip():
        raise ValueError("An objective is required.")
    for parent in parents:
        if validate_pipeline(parent):
            raise ValueError("A parent pipeline is invalid.")

    seen = {
        json.dumps(parent, sort_keys=True, allow_nan=False)
        for parent in parents
    }
    candidates = []
    attempts = []

    for index, parent in enumerate(parents):
        try:
            candidate = propose_pipeline(client, parent, objective)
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
            status = "proposed"

        attempts.append({
            "parent_index": index,
            "status": status,
            "pipeline": deepcopy(candidate),
        })

    return {"candidates": candidates, "attempts": attempts}
