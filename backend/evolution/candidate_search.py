"""Opt-in sequential search with measured candidate-ID selection.

This returns a separate experimental result format, not search-result.v1.
The original population-search function and frozen protocols are unchanged.
"""
from copy import deepcopy
from math import isfinite
from time import perf_counter

from backend.agents.comparison_execution import memory_record_hash
from backend.evolution.feedback_candidate_selector import FeedbackCandidateSelector
from backend.evolution.generation import build_next_population
from backend.evolution.lineage import pipeline_id, validate_generation_lineage
from backend.evolution.llm_scheduling import plan_feedback_guidance
from backend.evolution.population import evaluate_population
from backend.evolution.search_space import validate_classification_search_space
from backend.evolution.selection import select_survivors


def run_candidate_selection_search(
    space, X, y, *, client, numeric_columns, categorical_columns,
    max_evaluations: int, max_generations: int, search_timeout_seconds: float,
    timeout_seconds: float = 30, max_calls: int = 2,
    call_timeout_seconds: float = 300, pool_limit: int = 10,
    random_seed: int = 42, offspring_per_parent: int = 1,
    crossover_per_pair: int = 0, survivor_count: int = 1,
    validation_fraction: float = 0.2,
):
    """Run a fresh bounded search; no resume or concurrent shared execution.

    X/y must be development data only. The caller owns reserved-test isolation.
    Each pending configuration is attempted at most once in this run.
    """
    for name, value, minimum in (
        ("max_evaluations", max_evaluations, 1),
        ("max_generations", max_generations, 1),
        ("offspring_per_parent", offspring_per_parent, 1),
        ("crossover_per_pair", crossover_per_pair, 0),
        ("survivor_count", survivor_count, 1),
    ):
        if type(value) is not int or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}.")
    for name, value in (("search_timeout_seconds", search_timeout_seconds),
                        ("timeout_seconds", timeout_seconds)):
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not isfinite(value) or value <= 0):
            raise ValueError(f"{name} must be positive and finite.")
    if (isinstance(validation_fraction, bool)
            or not isinstance(validation_fraction, (int, float))
            or not isfinite(validation_fraction) or not 0 < validation_fraction < 1):
        raise ValueError("validation_fraction must be between 0 and 1.")
    checked = validate_classification_search_space(space)
    selector = FeedbackCandidateSelector(
        client, checked, pool_limit=pool_limit, random_seed=random_seed,
        max_calls=max_calls, timeout_seconds=call_timeout_seconds)
    allowed = {pipeline_id(item) for item in checked["candidates"]}
    parents = deepcopy(checked["reference_pipelines"])
    measured, failed, attempted, history = {}, {}, set(), []
    origins = {pipeline_id(item): {"operator": "initial_parent", "parent_ids": [],
                                "child_id": pipeline_id(item)} for item in parents}
    survivors = []
    started = perf_counter()
    deadline = started + search_timeout_seconds
    stop_reason = "max_generations"
    for generation in range(1, max_generations + 1):
        if perf_counter() >= deadline:
            stop_reason = "search_timeout"
            break
        remaining = max_evaluations - len(attempted)
        if remaining <= 0:
            stop_reason = "max_evaluations"
            break
        evolution_lineage = []
        evolution = build_next_population(
            parents, offspring_per_parent=offspring_per_parent,
            crossover_per_pair=crossover_per_pair,
            random_seed=random_seed + generation - 1,
            lineage=evolution_lineage, search_space=checked)
        validate_generation_lineage({"parents": parents,
            "candidate_pipelines": evolution, "lineage": evolution_lineage})
        population = deepcopy(evolution)
        if any(pipeline_id(item) not in allowed for item in population):
            raise ValueError("Evolution generated an outside-grid pipeline.")
        schedule = plan_feedback_guidance(
            generation=generation, max_generations=max_generations,
            measured_count=len(measured), parent_count=len(parents),
            remaining_evaluations=remaining, remaining_calls=selector.remaining_calls)
        # One selection per generation is the explicit initial policy.
        selection = None
        selection_origin = None
        selected_id = None
        if schedule["request_proposals"]:
            def current_known():
                return [*[entry["pipeline"] for entry in measured.values()],
                        *[entry["pipeline"] for entry in failed.values()], *population]
            selection = selector.propose(
                list(measured.values()), list(failed.values()), population,
                read_current_known=current_known, remaining_evaluations=remaining,
                deadline_at=deadline)
            if selection["status"] == "ready":
                child = selection["pipeline"]
                selected_id = pipeline_id(child)
                if selected_id not in allowed or selected_id in attempted:
                    raise ValueError("Selection failed final membership/novelty check.")
                population.append(deepcopy(child))
                selection_origin = {
                    "operator": "llm_candidate_selection", "parent_ids": [],
                    "child_id": selected_id,
                    "pool_sha256": selection["selection"]["pool"]["pool_sha256"],
                    "feedback_sha256": selection["feedback_sha256"],
                }
        cap = schedule["evaluation_cap"] if selected_id else remaining
        pending = [item for item in population if pipeline_id(item) not in attempted]
        if selected_id:
            pending.sort(key=lambda item: pipeline_id(item) != selected_id)
        pending = pending[:cap]
        report = {"ranked": [], "failures": [], "attempted_evaluations": 0}
        if pending and perf_counter() < deadline:
            report = evaluate_population(
                pending, X, y, numeric_columns=numeric_columns,
                categorical_columns=categorical_columns,
                validation_fraction=validation_fraction, random_seed=random_seed,
                timeout_seconds=timeout_seconds, deadline_at=deadline)
        # Require one diagnostic outcome for each actually attempted fit.
        outcomes = report["ranked"] + report["failures"]
        outcome_ids = [pipeline_id(entry["pipeline"]) for entry in outcomes]
        count = report.get("attempted_evaluations", len(outcomes))
        pending_ids = {pipeline_id(item) for item in pending}
        if (type(count) is not int or count != len(outcomes)
                or len(set(outcome_ids)) != count or count > cap
                or not set(outcome_ids) <= pending_ids
                or set(outcome_ids) & attempted):
            raise ValueError("Evaluation report violates fit/outcome accounting.")
        attempted.update(outcome_ids)
        measured.update((pipeline_id(entry["pipeline"]), deepcopy(entry))
                        for entry in report["ranked"])
        failed.update((pipeline_id(entry["pipeline"]), deepcopy(entry))
                      for entry in report["failures"])
        active = {
            "ranked": [measured[pipeline_id(item)] for item in population
                       if pipeline_id(item) in measured],
            "failures": [failed[pipeline_id(item)] for item in population
                         if pipeline_id(item) in failed],
        }
        active["ranked"].sort(key=lambda entry: entry["metrics"]["f1_macro"], reverse=True)
        eligible = [entry for entry in active["ranked"] if entry.get("converged") is True]
        if eligible:
            survivors = select_survivors(active, count=survivor_count)
        # Evolution lineage records real parents; selection has no genetic parent.
        for event in evolution_lineage:
            if event["status"] == "included" and event["child_id"] not in origins:
                origins[event["child_id"]] = deepcopy(event)
        if selection_origin:
            origins.setdefault(selected_id, deepcopy(selection_origin))
        history.append({
            "generation": generation, "parents": deepcopy(parents),
            "evolution_candidates": deepcopy(evolution),
            "evolution_lineage": deepcopy(evolution_lineage),
            "candidate_pipelines": deepcopy(population),
            "guidance_schedule": deepcopy(schedule),
            "actual_evaluation_cap": cap,
            "selection": deepcopy(selection), "selection_origin": selection_origin,
            "new_evaluations": count, "total_evaluations": len(attempted),
            "population": deepcopy(active), "survivors": deepcopy(survivors),
            "model_calls": selector.model_calls,
        })
        if perf_counter() >= deadline:
            stop_reason = "search_timeout"
            break
        if len(attempted) >= max_evaluations:
            stop_reason = "max_evaluations"
            break
        if not survivors:
            stop_reason = "no_eligible_survivors"
            break
        parents = [deepcopy(entry["pipeline"]) for entry in survivors]
    result = {
        "schema_version": "candidate-selection-search/1.0",
        "configuration": {
            "max_evaluations": max_evaluations, "max_generations": max_generations,
            "max_calls": max_calls, "pool_limit": pool_limit, "random_seed": random_seed,
            "search_timeout_seconds": search_timeout_seconds,
            "timeout_seconds": timeout_seconds, "call_timeout_seconds": call_timeout_seconds,
            "offspring_per_parent": offspring_per_parent,
            "crossover_per_pair": crossover_per_pair, "survivor_count": survivor_count,
            "validation_fraction": validation_fraction,
            "numeric_columns": deepcopy(numeric_columns),
            "categorical_columns": deepcopy(categorical_columns),
            "selection_policy": "one_candidate_after_measured_feedback_v1",
            "space_sha256": memory_record_hash(checked),
        },
        "history": history, "total_evaluations": len(attempted),
        "model_calls": selector.model_calls, "stop_reason": stop_reason,
        "duration_seconds": perf_counter() - started,
        "survivors": deepcopy(survivors),
        "best_pipeline": deepcopy(survivors[0]["pipeline"]) if survivors else None,
        "origins": origins,
        "limitations": [
            "Experimental fresh sequential run; no checkpoint resume or shared-worker claims.",
            "Development validation only; test isolation is the caller's responsibility.",
            "Origin records describe provenance, not causal improvement.",
            "Provider adapters must honor forwarded timeouts; no hard provider process kill.",
            "Separate result format; do not pass to the legacy search-record/reporting APIs.",
        ],
    }
    result["result_sha256"] = memory_record_hash(result)
    validate_candidate_selection_result(result, checked)
    return result


def validate_candidate_selection_result(result, space):
    """Check the experimental format, recorded outcomes, budgets and origins."""
    source = deepcopy(result)
    if not isinstance(source, dict):
        raise ValueError("Candidate search result must be a dictionary.")
    digest = source.pop("result_sha256", None)
    if digest != memory_record_hash(source):
        raise ValueError("Candidate search result hash mismatch.")
    if source.get("schema_version") != "candidate-selection-search/1.0":
        raise ValueError("Unsupported candidate search result version.")
    checked = validate_classification_search_space(space)
    allowed = {pipeline_id(item) for item in checked["candidates"]}
    configuration = source["configuration"]
    if configuration["space_sha256"] != memory_record_hash(checked):
        raise ValueError("Recorded search space differs.")
    outcomes, total_calls, recorded_outcomes, measured_ids = set(), 0, {}, set()
    expected_origins = {pipeline_id(item): {"operator": "initial_parent", "parent_ids": [],
                                          "child_id": pipeline_id(item)}
                        for item in checked["reference_pipelines"]}
    for index, entry in enumerate(source["history"], 1):
        if entry["generation"] != index:
            raise ValueError("History must start at generation one and be sequential.")
        expected_schedule = plan_feedback_guidance(
            generation=index, max_generations=configuration["max_generations"],
            measured_count=len(measured_ids), parent_count=len(entry["parents"]),
            remaining_evaluations=configuration["max_evaluations"] - len(outcomes),
            remaining_calls=configuration["max_calls"] - total_calls)
        if entry["guidance_schedule"] != expected_schedule:
            raise ValueError("Recorded scheduling differs from prior evidence/budget.")
        validate_generation_lineage({"parents": entry["parents"],
            "candidate_pipelines": entry["evolution_candidates"],
            "lineage": entry["evolution_lineage"]})
        candidates = entry["candidate_pipelines"]
        ids = [pipeline_id(item) for item in candidates]
        if len(ids) != len(set(ids)) or not set(ids) <= allowed:
            raise ValueError("Recorded candidate membership is invalid.")
        selection = entry["selection"]
        origin = entry["selection_origin"]
        expected_cap = (expected_schedule["evaluation_cap"] if origin is not None
                        else configuration["max_evaluations"] - len(outcomes))
        if entry["actual_evaluation_cap"] != expected_cap:
            raise ValueError("Recorded generation evaluation cap differs.")
        expected_candidates = deepcopy(entry["evolution_candidates"])
        if selection is not None:
            if selection["model_calls"] != total_calls + int(selection["model_called"]):
                raise ValueError("Recorded call count is inconsistent.")
            total_calls = selection["model_calls"]
            if selection["status"] == "ready":
                child = selection["pipeline"]
                child_id = pipeline_id(child)
                inner = selection["selection"]
                pool = deepcopy(inner["pool"])
                pool_hash = pool.pop("pool_sha256")
                if pool_hash != memory_record_hash(pool):
                    raise ValueError("Recorded pool hash mismatch.")
                if {"candidate_id": memory_record_hash(child), "pipeline": child} not in pool["candidates"]:
                    raise ValueError("Selected child is absent from its pool.")
                if origin != {"operator": "llm_candidate_selection", "parent_ids": [],
                              "child_id": child_id, "pool_sha256": pool_hash,
                              "feedback_sha256": selection["feedback_sha256"]}:
                    raise ValueError("Selection origin is inconsistent.")
                expected_candidates.append(child)
            elif origin is not None:
                raise ValueError("Nonadmitted selection has an origin event.")
        elif origin is not None:
            raise ValueError("Origin event lacks a selection.")
        if candidates != expected_candidates or entry["model_calls"] != total_calls:
            raise ValueError("Recorded candidate/call history differs.")
        for event in entry["evolution_lineage"]:
            if event["status"] == "included":
                expected_origins.setdefault(event["child_id"], deepcopy(event))
        if origin is not None:
            expected_origins.setdefault(origin["child_id"], deepcopy(origin))
        population = entry["population"]
        for item in population["ranked"]:
            score = item.get("metrics", {}).get("f1_macro")
            if (isinstance(score, bool) or not isinstance(score, (int, float))
                    or not isfinite(score) or not 0 <= score <= 1
                    or type(item.get("converged")) is not bool):
                raise ValueError("Recorded evaluation score/convergence is invalid.")
        for field in ("ranked", "failures"):
            for item in population[field]:
                identifier = pipeline_id(item["pipeline"])
                content = memory_record_hash({"status": field, "record": item})
                if identifier in recorded_outcomes and recorded_outcomes[identifier] != content:
                    raise ValueError("Cached evaluation outcome changed.")
                recorded_outcomes[identifier] = content
        current = {pipeline_id(item["pipeline"])
                   for item in population["ranked"] + population["failures"]}
        if len(current) != len(population["ranked"]) + len(population["failures"]):
            raise ValueError("Duplicate outcome within generation.")
        if not current <= set(ids):
            raise ValueError("Evaluation outcome is absent from recorded candidates.")
        new_count = len(current - outcomes)
        outcomes.update(current)
        measured_ids.update(pipeline_id(item["pipeline"]) for item in population["ranked"])
        if (entry["new_evaluations"] != new_count
                or entry["total_evaluations"] != len(outcomes)
                or new_count > entry["actual_evaluation_cap"]):
            raise ValueError("Recorded evaluation count differs from outcomes/cap.")
        if any(item.get("converged") is not True for item in entry["survivors"]):
            raise ValueError("Nonconverged survivor recorded.")
    if (len(source["history"]) > configuration["max_generations"]
            or source["total_evaluations"] != len(outcomes)
            or len(outcomes) > configuration["max_evaluations"]
            or source["model_calls"] != total_calls
            or total_calls > configuration["max_calls"]):
        raise ValueError("Result exceeds its recorded budgets.")
    survivors = source["survivors"]
    if source["history"] and survivors != source["history"][-1]["survivors"]:
        raise ValueError("Final survivors differ from history.")
    expected_best = survivors[0]["pipeline"] if survivors else None
    if source["best_pipeline"] != expected_best:
        raise ValueError("Best pipeline differs from survivors.")
    if source["origins"] != expected_origins:
        raise ValueError("Final origins differ from recorded history.")
