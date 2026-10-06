"""Bounded unseen candidates for a future selector; no fits or provider calls."""

from copy import deepcopy
from random import Random

from backend.agents.comparison_execution import memory_record_hash
from backend.evolution.search_space import (
    canonical_grid_candidate,
    validate_classification_search_space,
)


def build_unseen_candidate_pool(
    space: dict,
    known_pipelines: list[dict],
    *,
    limit: int = 10,
    random_seed: int = 42,
) -> dict:
    """Uniformly sample canonical grid members without replacement.

    Callers supply evaluated, failed, and pending configurations together.
    Known configurations must belong to this grid; mismatched contexts fail
    closed. The pool is a snapshot, not a reservation or a budget approval.
    """
    if type(limit) is not int or not 1 <= limit <= 50:
        raise ValueError("Pool limit must be an integer from 1 to 50.")
    if type(random_seed) is not int or not 0 <= random_seed <= 2**32 - 1:
        raise ValueError("Sampling seed must be an unsigned 32-bit integer.")
    if not isinstance(known_pipelines, list):
        raise ValueError("Known pipelines must be a list.")

    checked = validate_classification_search_space(space)
    excluded_ids = {
        memory_record_hash(canonical_grid_candidate(item, checked["candidates"]))
        for item in known_pipelines
    }
    remaining = [
        {
            "candidate_id": memory_record_hash(pipeline),
            "pipeline": deepcopy(pipeline),
        }
        for pipeline in checked["candidates"]
        if memory_record_hash(pipeline) not in excluded_ids
    ]
    # Sort before shuffling so sampling does not depend on grid enumeration.
    remaining.sort(key=lambda entry: entry["candidate_id"])
    Random(random_seed).shuffle(remaining)
    selected = remaining[:limit]

    result = {
        "schema_version": "1.0",
        "sampling_policy": "uniform_without_replacement_v1",
        "space_sha256": memory_record_hash(checked),
        "excluded_sha256": memory_record_hash(sorted(excluded_ids)),
        "random_seed": random_seed,
        "requested_limit": limit,
        "total_count": checked["candidate_count"],
        "known_count": len(known_pipelines),
        "excluded_count": len(excluded_ids),
        "remaining_count": len(remaining),
        "selected_count": len(selected),
        "omitted_count": len(remaining) - len(selected),
        "status": "ready" if selected else "exhausted",
        "candidates": selected,
    }
    result["pool_sha256"] = memory_record_hash(result)
    return result
