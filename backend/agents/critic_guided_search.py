from __future__ import annotations

from copy import deepcopy
import json
from math import isfinite

import pandas as pd

from backend.agents.assessed_search import run_assessed_population_search
from backend.agents.critic import validate_comparison_critique
from backend.memory.comparison_records import verify_comparison_record
from backend.memory.storage import LocalMemoryStore
from backend.memory.assessment_records import memory_record_hash


def select_critic_search_parents(record: dict, review: dict) -> list[dict]:
    """Select independent, unique pipelines from conclusive reviewed pairs."""
    snapshot = deepcopy(record)
    critique = deepcopy(review)
    validate_comparison_critique(critique, snapshot)
    parents = []
    seen = set()

    for planned, measured, decision in zip(
        snapshot["plan"]["comparisons"],
        snapshot["result"]["comparisons"],
        critique["reviews"],
        strict=True,
    ):
        outcome = decision["outcome"]
        if outcome in {"inconclusive_failure", "inconclusive_nonconvergence"}:
            continue
        side = (
            "candidate"
            if outcome == "candidate_better_on_holdout"
            else "baseline"
        )
        if (
            measured[side]["status"] != "completed"
            or measured[side]["converged"] is not True
        ):
            raise ValueError("A selected search parent must have a converged fit.")
        pipeline = deepcopy(planned[side])
        identity = json.dumps(pipeline, sort_keys=True, allow_nan=False)
        if identity not in seen:
            parents.append(pipeline)
            seen.add(identity)

    if not parents:
        raise ValueError("No conclusive comparison provides a search parent.")
    return parents


def run_critic_guided_population_search(
    record: dict,
    review: dict,
    X: pd.DataFrame,
    y: pd.Series,
    *,
    assessment_store: LocalMemoryStore,
    offspring_per_parent: int,
    survivor_count: int,
    max_generations: int,
    max_evaluations: int,
    timeout_seconds: float,
    search_timeout_seconds: float,
    random_seed: int | None = None,
    max_memory_records: int = 1000,
) -> dict:
    """Run bounded mutation search from verified Critic-selected parents."""
    if not isinstance(X, pd.DataFrame) or not isinstance(y, pd.Series):
        raise ValueError("Features must be a DataFrame and target a Series.")
    if not isinstance(assessment_store, LocalMemoryStore):
        raise ValueError("An assessment memory store is required.")
    for name, value in (
        ("offspring_per_parent", offspring_per_parent),
        ("survivor_count", survivor_count),
        ("max_generations", max_generations),
        ("max_evaluations", max_evaluations),
        ("max_memory_records", max_memory_records),
    ):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    for name, value in (
        ("timeout_seconds", timeout_seconds),
        ("search_timeout_seconds", search_timeout_seconds),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not isfinite(value)
            or value <= 0
        ):
            raise ValueError(f"{name} must be positive and finite.")
    snapshot = deepcopy(record)
    critique = deepcopy(review)
    features = X.copy(deep=True)
    target = y.copy(deep=True)

    verify_comparison_record(snapshot, features, target)
    parents = select_critic_search_parents(snapshot, critique)
    settings = snapshot["plan"]["settings"]
    seed = settings["random_seed"] if random_seed is None else random_seed
    if seed != settings["random_seed"] or isinstance(seed, bool):
        raise ValueError("Search seed must match the reviewed evaluation protocol.")

    response = run_assessed_population_search(
        deepcopy(parents),
        features,
        target,
        offspring_per_parent=offspring_per_parent,
        survivor_count=survivor_count,
        max_generations=max_generations,
        max_evaluations=max_evaluations,
        timeout_seconds=timeout_seconds,
        search_timeout_seconds=search_timeout_seconds,
        validation_fraction=settings["validation_fraction"],
        random_seed=seed,
        assessment_store=assessment_store,
        dataset_version_id=snapshot["dataset_version_id"],
        evaluation_protocol_id=snapshot["evaluation_protocol_id"],
        max_memory_records=max_memory_records,
    )
    return {
        "source_comparison": {
            "record_id": snapshot["record_id"],
            "sha256": memory_record_hash(snapshot),
        },
        "critic_review": deepcopy(critique),
        "initial_parents": deepcopy(parents),
        "assessed_search": deepcopy(response),
        "promotion_allowed": False,
    }
