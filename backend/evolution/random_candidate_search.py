"""Matched local random-choice control using the existing sequential search engine."""
from copy import deepcopy
import json
from random import Random

from backend.evolution.candidate_search import (
    run_candidate_selection_search, validate_candidate_selection_result,
)
from backend.evolution.search_space import validate_classification_search_space
from backend.memory.assessment_records import memory_record_hash

VERSION = "random-candidate-search/1.0"
POLICY = "uniform_pool_choice_sha256_seed_v1"


def _choice(pool, seed, attempt):
    value = memory_record_hash({
        "seed": seed, "attempt": attempt,
        "pool_sha256": pool["pool_sha256"],
    })
    return Random(int(value, 16)).choice(pool["candidates"])["candidate_id"]


class _LocalRandomBackend:
    """Private protocol adapter; no network, model, or measured-score reasoning."""
    def __init__(self, seed):
        self.seed = seed
        self.choices = []

    def generate(self, prompt, *, schema, timeout_seconds):
        data = json.loads(prompt.split("\n", 1)[1])
        pool = {
            "pool_sha256": data["pool_sha256"],
            "candidates": data["candidates"],
        }
        attempt = len(self.choices) + 1
        identifier = _choice(pool, self.seed, attempt)
        self.choices.append({
            "attempt": attempt,
            "pool_sha256": pool["pool_sha256"],
            "candidate_id": identifier,
        })
        return json.dumps({
            "pool_sha256": pool["pool_sha256"],
            "candidate_id": identifier,
        })


def _to_random_selection(selection, choices):
    selection["selection_attempted"] = selection["model_called"]
    selection["model_called"] = False
    selection["selection_attempts"] = selection["model_calls"]
    selection["model_calls"] = 0
    selection["remaining_selections"] = selection.pop("remaining_calls")
    if selection["status"] == "call_budget_exhausted":
        selection["status"] = "selection_budget_exhausted"
    inner = selection.get("selection")
    if inner is not None:
        _to_random_selection(inner, choices)
    if "pool" in selection:
        selection["random_choice"] = (
            deepcopy(choices[selection["selection_attempts"] - 1])
            if selection["selection_attempted"] else None
        )


def run_random_candidate_selection_search(
    space, X, y, *, max_selections=2,
    selection_timeout_seconds=300, selection_seed=42, **search_options
):
    """Same engine/pool/feedback/admission rules; uniform random pool selection.

    max_selections matches the guided arm's max_calls decision budget. There
    are zero provider calls. Search trajectories may diverge after selection.
    """
    if type(selection_seed) is not int or not 0 <= selection_seed <= 2**32 - 1:
        raise ValueError("selection_seed must be a uint32 integer.")
    if any(
        key in search_options
        for key in ("client", "max_calls", "call_timeout_seconds")
    ):
        raise ValueError(
            "Random control accepts no provider client or provider-call options."
        )
    backend = _LocalRandomBackend(selection_seed)
    result = run_candidate_selection_search(
        space, X, y, client=backend,
        max_calls=max_selections,
        call_timeout_seconds=selection_timeout_seconds,
        **search_options,
    )
    if result["model_calls"] != len(backend.choices):
        raise ValueError("Local decision accounting differs from engine attempts.")

    result["schema_version"] = VERSION
    configuration = result["configuration"]
    configuration["max_selections"] = configuration.pop("max_calls")
    configuration["selection_timeout_seconds"] = configuration.pop(
        "call_timeout_seconds"
    )
    configuration.update(
        selection_method="random",
        selection_seed=selection_seed,
        random_choice_policy=POLICY,
    )
    result["selection_attempts"] = result["model_calls"]
    result["model_calls"] = 0

    for entry in result["history"]:
        entry["selection_attempts"] = entry["model_calls"]
        entry["model_calls"] = 0
        if entry["selection"] is not None:
            _to_random_selection(entry["selection"], backend.choices)
        if entry["selection_origin"] is not None:
            entry["selection_origin"]["operator"] = "random_candidate_selection"

    for origin in result["origins"].values():
        if origin["operator"] == "llm_candidate_selection":
            origin["operator"] = "random_candidate_selection"

    result["limitations"] = [
        "Fresh sequential control; no checkpoint resume or shared-worker claims.",
        "Development validation only; reserved-test isolation is the caller's responsibility.",
        "Same pool rules and scheduling; later search trajectories and pools may differ.",
        "Local prompt/response hashes describe adapter data, not LLM generation.",
        "Uniform configurations, not uniform model families; grid imbalance remains.",
        "Origin records describe provenance, not causal improvement.",
    ]
    result.pop("result_sha256")
    result["result_sha256"] = memory_record_hash(result)
    validate_random_candidate_selection_result(result, space)
    return result


def _restore_selection(selection, seed, allowed):
    if (
        selection["model_called"] is not False
        or type(selection["model_calls"]) is not int
        or selection["model_calls"] != 0
    ):
        raise ValueError("Random selection must record zero provider calls.")
    attempted = selection.pop("selection_attempted")
    if type(attempted) is not bool:
        raise ValueError("Selection attempt flag must be boolean.")
    count = selection.pop("selection_attempts")
    if type(count) is not int or count < 0:
        raise ValueError("Selection attempts must be a nonnegative integer.")

    selection["model_called"] = attempted
    selection["model_calls"] = count
    selection["remaining_calls"] = selection.pop("remaining_selections")
    if selection["status"] == "selection_budget_exhausted":
        selection["status"] = "call_budget_exhausted"

    if "pool" in selection:
        pool = selection["pool"]
        payload = deepcopy(pool)
        if payload.pop("pool_sha256") != memory_record_hash(payload):
            raise ValueError("Random pool hash mismatch.")
        ids = [item["candidate_id"] for item in pool["candidates"]]
        if len(ids) != len(set(ids)) or any(
            item["candidate_id"] not in allowed
            or item["candidate_id"] != memory_record_hash(item["pipeline"])
            for item in pool["candidates"]
        ):
            raise ValueError("Random pool membership differs from the grid.")

        choice = selection.pop("random_choice")
        if attempted:
            expected = {
                "attempt": count,
                "pool_sha256": pool["pool_sha256"],
                "candidate_id": _choice(pool, seed, count),
            }
            if (
                choice != expected
                or selection["candidate_id"] != expected["candidate_id"]
                or selection["status"] != "selected"
                or memory_record_hash(selection["pipeline"])
                != expected["candidate_id"]
            ):
                raise ValueError(
                    "Recorded random choice differs from deterministic replay."
                )
        elif choice is not None:
            raise ValueError("Random choice recorded without an attempt.")

    if selection.get("selection") is not None:
        _restore_selection(selection["selection"], seed, allowed)
        inner = selection["selection"]
        if (
            inner["model_called"] != attempted
            or inner["model_calls"] != count
            or inner["remaining_calls"] != selection["remaining_calls"]
        ):
            raise ValueError("Nested random decision counters differ.")
        if selection["status"] == "ready" and (
            selection["pipeline"] != inner["pipeline"]
            or selection["candidate_id"] != inner["candidate_id"]
        ):
            raise ValueError(
                "Admitted random choice differs from the selected pipeline."
            )


def validate_random_candidate_selection_result(result, space):
    source = deepcopy(result)
    if not isinstance(source, dict):
        raise ValueError("Random result must be a dictionary.")
    digest = source.pop("result_sha256", None)
    if digest != memory_record_hash(source) or source.get("schema_version") != VERSION:
        raise ValueError("Random result version/hash mismatch.")

    allowed = {
        memory_record_hash(item)
        for item in validate_classification_search_space(space)["candidates"]
    }
    configuration = source["configuration"]
    seed = configuration.pop("selection_seed")
    if type(seed) is not int or not 0 <= seed <= 2**32 - 1:
        raise ValueError("Invalid selection seed.")
    if (
        configuration.pop("selection_method") != "random"
        or configuration.pop("random_choice_policy") != POLICY
    ):
        raise ValueError("Invalid random selection method/policy.")

    configuration["max_calls"] = configuration.pop("max_selections")
    configuration["call_timeout_seconds"] = configuration.pop(
        "selection_timeout_seconds"
    )
    for entry in [source, *source["history"]]:
        if type(entry["model_calls"]) is not int or entry["model_calls"] != 0:
            raise ValueError("Random search must record zero provider calls.")
        entry["model_calls"] = entry.pop("selection_attempts")
        if type(entry["model_calls"]) is not int or entry["model_calls"] < 0:
            raise ValueError("Invalid random attempt count.")

    for entry in source["history"]:
        if entry["selection"] is not None:
            _restore_selection(entry["selection"], seed, allowed)
        if entry["selection_origin"] is not None:
            if entry["selection_origin"]["operator"] != "random_candidate_selection":
                raise ValueError("Invalid random selection origin.")
            entry["selection_origin"]["operator"] = "llm_candidate_selection"

    for origin in source["origins"].values():
        if origin["operator"] == "llm_candidate_selection":
            raise ValueError("Random search cannot claim LLM ancestry.")
        if origin["operator"] == "random_candidate_selection":
            origin["operator"] = "llm_candidate_selection"

    # Reuse the engine validator with decision counters restored in a private
    # copy. This copy is never returned or saved as a provider-call record.
    source["schema_version"] = "candidate-selection-search/1.0"
    source["result_sha256"] = memory_record_hash(source)
    validate_candidate_selection_result(source, space)
