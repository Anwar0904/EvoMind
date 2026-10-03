from __future__ import annotations

from copy import deepcopy
from math import isfinite
from pathlib import Path

from backend.agents.critic import validate_comparison_critique
from backend.agents.critic_guided_search import select_critic_search_parents
from backend.evolution.records import (
    build_assessed_search_record,
    load_search_record,
    save_search_record,
    validate_search_assessment,
    validate_search_record,
)
from backend.evolution.storage import LocalSearchStore
from backend.memory.comparison_records import load_comparison_record
from backend.memory.storage import LocalMemoryStore
from backend.memory.assessment_records import memory_record_hash


def validate_critic_search_provenance(
    record: dict,
    *,
    assessment_store: LocalMemoryStore,
    comparison_store: LocalMemoryStore,
) -> dict:
    """Verify a search's persisted assessment and comparison guidance."""
    snapshot = deepcopy(record)
    validate_search_record(snapshot)
    assessment_source = validate_search_assessment(snapshot, assessment_store)
    configuration = snapshot["configuration"]
    guidance = configuration.get("critic_guidance")
    if not isinstance(guidance, dict) or set(guidance) != {
        "source_comparison", "critic_review", "initial_parents"
    }:
        raise ValueError("Search requires complete Critic guidance.")
    reference = guidance["source_comparison"]
    if not isinstance(reference, dict) or set(reference) != {"record_id", "sha256"}:
        raise ValueError("Invalid source comparison reference.")
    comparison = load_comparison_record(reference["record_id"], comparison_store)
    if reference["sha256"] != memory_record_hash(comparison):
        raise ValueError("Source comparison hash does not match.")
    for name in ("dataset_version_id", "evaluation_protocol_id"):
        if snapshot[name] != comparison[name]:
            raise ValueError(f"Search and comparison disagree on {name}.")
    if memory_record_hash(assessment_source["assessment"]) != memory_record_hash(
        comparison["assessment"]
    ):
        raise ValueError("Search assessment does not match the comparison assessment.")

    fingerprints = configuration.get("data_fingerprints")
    if (
        not isinstance(fingerprints, dict)
        or fingerprints.get("development")
        != comparison["result"]["development_fingerprint"]
    ):
        raise ValueError("Search data fingerprint does not match the comparison.")
    validate_comparison_critique(guidance["critic_review"], comparison)
    if guidance["critic_review"]["source_comparison"] != reference:
        raise ValueError("Critic review and search source references disagree.")
    expected_parents = select_critic_search_parents(
        comparison, guidance["critic_review"]
    )
    if guidance["initial_parents"] != expected_parents:
        raise ValueError("Saved search parents do not match Critic selection.")
    if snapshot["result"]["history"][0]["parents"] != expected_parents:
        raise ValueError("Search history did not start from Critic-selected parents.")

    for name, value in comparison["plan"]["settings"].items():
        if configuration.get(name) != value:
            raise ValueError(f"Search setting does not match comparison: {name}")
    for name in (
        "offspring_per_parent", "survivor_count", "max_generations", "max_evaluations"
    ):
        value = configuration.get(name)
        if type(value) is not int or value < 1:
            raise ValueError(f"Critic-guided search requires positive integer {name}.")
    for name in ("timeout_seconds", "search_timeout_seconds"):
        value = configuration.get(name)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not isfinite(value)
            or value <= 0
        ):
            raise ValueError(f"Critic-guided search requires positive finite {name}.")
    if snapshot["result"]["total_evaluations"] > configuration["max_evaluations"]:
        raise ValueError("Saved search exceeds its evaluation budget.")
    if len(snapshot["result"]["history"]) > configuration["max_generations"]:
        raise ValueError("Saved search exceeds its generation budget.")
    if configuration.get("llm_enabled", False) is not False:
        raise ValueError("This Critic-guided bridge records mutation-only search.")
    return deepcopy(comparison)


def build_critic_guided_search_record(
    response: dict,
    *,
    configuration: dict,
    assessment_store: LocalMemoryStore,
    comparison_store: LocalMemoryStore,
    search_id: str | None = None,
) -> dict:
    """Build an assessment-linked search with verifiable Critic guidance."""
    snapshot = deepcopy(response)
    saved_configuration = deepcopy(configuration)
    if "critic_guidance" in saved_configuration:
        raise ValueError("Caller configuration already contains Critic guidance.")
    saved_configuration["critic_guidance"] = {
        "source_comparison": deepcopy(snapshot["source_comparison"]),
        "critic_review": deepcopy(snapshot["critic_review"]),
        "initial_parents": deepcopy(snapshot["initial_parents"]),
    }
    record = build_assessed_search_record(
        snapshot["assessed_search"],
        configuration=saved_configuration,
        assessment_store=assessment_store,
        search_id=search_id,
    )
    validate_critic_search_provenance(
        record,
        assessment_store=assessment_store,
        comparison_store=comparison_store,
    )
    return record


def save_critic_guided_search_record(
    record: dict,
    store: LocalSearchStore,
    *,
    assessment_store: LocalMemoryStore,
    comparison_store: LocalMemoryStore,
) -> Path:
    """Verify source guidance before immutable search publication."""
    snapshot = deepcopy(record)
    validate_critic_search_provenance(
        snapshot,
        assessment_store=assessment_store,
        comparison_store=comparison_store,
    )
    return save_search_record(snapshot, store, assessment_store=assessment_store)


def load_critic_guided_search_record(
    search_id: str,
    store: LocalSearchStore,
    *,
    assessment_store: LocalMemoryStore,
    comparison_store: LocalMemoryStore,
) -> dict:
    """Read a search and reverify its assessment and comparison sources."""
    record = load_search_record(search_id, store, assessment_store=assessment_store)
    validate_critic_search_provenance(
        record,
        assessment_store=assessment_store,
        comparison_store=comparison_store,
    )
    return deepcopy(record)
