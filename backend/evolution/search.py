from backend.ml.selection_metrics import resolve_metric
from copy import deepcopy
from backend.evolution.llm_feedback import build_llm_feedback
from backend.memory.storage import LocalMemoryStore
from backend.evolution.environment import current_search_environment
from collections.abc import Callable

from backend.evolution.lineage import build_lineage_event, pipeline_id

from math import isfinite
from time import perf_counter
import json

import pandas as pd

from backend.ai.interfaces import LLMClient
from backend.evolution.generation import build_next_population
from backend.evolution.llm_offspring import generate_llm_offspring
from backend.evolution.population import evaluate_population
from backend.evolution.selection import select_survivors


def _pipeline_key(pipeline: dict) -> str:
    return json.dumps(pipeline, sort_keys=True, allow_nan=False)


def run_population_search(
    initial_parents: list[dict],
    X: pd.DataFrame,
    y: pd.Series,
    *,
    offspring_per_parent: int,
    survivor_count: int,
    max_generations: int,
    numeric_columns: list[str],
    categorical_columns: list[str],
    validation_fraction: float,
    random_seed: int,
    timeout_seconds: float,
    llm_client: LLMClient | None = None,
    objective: str = "Improve validation macro F1",
    crossover_per_pair: int = 0,
    max_evaluations: int | None = None,
    search_timeout_seconds: float | None = None,
    on_checkpoint: Callable[[dict], None] | None = None,
    resume_checkpoint: dict | None = None,
    assessment_store: LocalMemoryStore | None = None,
    search_space: dict | None = None,
    llm_scheduling: str = "legacy",
    llm_feedback_format: str = "legacy",
    selection_metric: str = "f1_macro",
) -> dict:
    """Run bounded hybrid generations with an evaluation cache."""

    selection_metric = resolve_metric("classification", selection_metric)
    if (
        not isinstance(llm_scheduling, str)
        or llm_scheduling not in {"legacy", "after_measured_feedback"}
    ):
        raise ValueError("Unknown LLM scheduling policy.")
    if llm_scheduling != "legacy" and llm_client is None:
        raise ValueError("Measured-feedback scheduling requires an LLM client.")
    if (
        not isinstance(llm_feedback_format, str)
        or llm_feedback_format not in {"legacy", "compact"}
    ):
        raise ValueError("Unknown LLM feedback format.")
    if llm_feedback_format != "legacy" and llm_client is None:
        raise ValueError("Compact feedback requires an LLM client.")
    if on_checkpoint is not None and not callable(on_checkpoint):
        raise ValueError("on_checkpoint must be callable or None.")
    if (
        isinstance(crossover_per_pair, bool)
        or not isinstance(crossover_per_pair, int)
        or crossover_per_pair < 0
    ):
        raise ValueError("crossover_per_pair must be a non-negative integer.")
    if not initial_parents:
        raise ValueError("At least one initial parent is required.")
    if llm_client is not None and (
        not isinstance(objective, str) or not objective.strip()
    ):
        raise ValueError("An objective is required for LLM proposals.")
    for name, value in (
        ("offspring_per_parent", offspring_per_parent),
        ("survivor_count", survivor_count),
        ("max_generations", max_generations),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    if (
        isinstance(random_seed, bool)
        or not isinstance(random_seed, int)
        or not 0 <= random_seed < 2**32
    ):
        raise ValueError("random_seed must be an integer from 0 to 2**32 - 1.")

    if max_evaluations is not None and (
        isinstance(max_evaluations, bool)
        or not isinstance(max_evaluations, int)
        or max_evaluations < 1
    ):
        raise ValueError("max_evaluations must be a positive integer or None.")

    if search_timeout_seconds is not None and (
        isinstance(search_timeout_seconds, bool)
        or not isinstance(search_timeout_seconds, (int, float))
        or not isfinite(search_timeout_seconds)
        or search_timeout_seconds <= 0
    ):
        raise ValueError("search_timeout_seconds must be positive and finite.")


    space_description = None
    allowed_pipeline_keys = None
    if search_space is not None:
        from backend.evolution.search_space import (
            ClassificationSpaceClient,
            describe_classification_search_space,
            validate_classification_search_space,
        )

        search_space = validate_classification_search_space(search_space)
        space_description = describe_classification_search_space(search_space)
        if initial_parents != search_space["reference_pipelines"]:
            raise ValueError("Initial parents differ from shared-space references.")
        allowed_pipeline_keys = {
            _pipeline_key(item) for item in search_space["candidates"]
        }
        if llm_client is not None:
            llm_client = ClassificationSpaceClient(llm_client, search_space)

    if selection_metric != "f1_macro":
        objective = "Maximize validation accuracy"

    restored = None
    if resume_checkpoint is not None:
        if llm_client is not None:
            raise ValueError("LLM checkpoint resume is not supported yet.")
        from backend.evolution.resume import prepare_search_resume

        restored = prepare_search_resume(
            resume_checkpoint,
            X,
            y,
            initial_parents=initial_parents,
            assessment_store=assessment_store,
            configuration={
                "offspring_per_parent": offspring_per_parent,
                "survivor_count": survivor_count,
                "max_generations": max_generations,
                "numeric_columns": numeric_columns,
                "categorical_columns": categorical_columns,
                "validation_fraction": validation_fraction,
                "random_seed": random_seed,
                "timeout_seconds": timeout_seconds,
                "crossover_per_pair": crossover_per_pair,
                "max_evaluations": max_evaluations,
                "search_timeout_seconds": search_timeout_seconds,
                "search_space": deepcopy(space_description),
                "selection_metric": selection_metric,
            },
        )

    elapsed_before = 0.0 if restored is None else restored["duration_seconds"]
    search_environment = current_search_environment()
    started = perf_counter()
    deadline_at = (
        None if search_timeout_seconds is None
        else started + search_timeout_seconds - elapsed_before
    )
    deadline_options = (
        {} if deadline_at is None else {"deadline_at": deadline_at}
    )
    survivors = [] if restored is None else restored["survivors"]
    total_evaluations = (
        0 if restored is None else restored["total_evaluations"]
    )
    stop_reason = "max_generations"
    parents = (
        deepcopy(initial_parents) if restored is None
        else restored["next_parents"]
    )
    measured = (
        {} if restored is None else {
            _pipeline_key(entry["pipeline"]): entry
            for entry in restored["measured"]
        }
    )
    failed = (
        {} if restored is None else {
            _pipeline_key(entry["pipeline"]): entry
            for entry in restored["failed"]
        }
    )
    if allowed_pipeline_keys is not None and restored is not None:
        recorded = [
            *parents,
            *[entry["pipeline"] for entry in measured.values()],
            *[entry["pipeline"] for entry in failed.values()],
        ]
        if any(_pipeline_key(item) not in allowed_pipeline_keys for item in recorded):
            raise ValueError("Checkpoint contains an outside-grid pipeline.")
    history = [] if restored is None else restored["history"]
    first_generation = (
        1 if restored is None else restored["completed_generations"] + 1
    )
    last_generation = max_generations
    if restored is not None:
        if (
            search_timeout_seconds is not None
            and elapsed_before >= search_timeout_seconds
        ):
            stop_reason = "search_timeout"
            last_generation = first_generation - 1
        elif (
            max_evaluations is not None
            and total_evaluations >= max_evaluations
        ):
            stop_reason = "max_evaluations"
            last_generation = first_generation - 1

    for generation in range(first_generation, last_generation + 1):
        if deadline_at is not None and perf_counter() >= deadline_at:
            stop_reason = "search_timeout"
            break
        lineage = []
        population = build_next_population(parents, offspring_per_parent=offspring_per_parent, crossover_per_pair=crossover_per_pair, random_seed=random_seed + generation - 1, lineage=lineage, **({} if search_space is None else {"search_space": search_space}))
        llm_attempts = []
        guidance_schedule = None
        scheduled_llm_keys = set()
        request_llm = llm_client is not None
        proposal_options = {}
        if request_llm and llm_scheduling == "after_measured_feedback":
            from backend.evolution.llm_scheduling import plan_feedback_guidance

            remaining_calls = getattr(llm_client, "remaining_calls", None)
            if type(remaining_calls) is not int:
                remaining_calls = None
            guidance_schedule = plan_feedback_guidance(
                generation=generation,
                max_generations=max_generations,
                measured_count=len(measured),
                parent_count=len(parents),
                remaining_evaluations=(
                    None if max_evaluations is None
                    else max_evaluations - total_evaluations
                ),
                remaining_calls=remaining_calls,
            )
            request_llm = guidance_schedule["request_proposals"]
            if request_llm:
                proposal_options["max_attempts"] = guidance_schedule["max_proposals"]
        if request_llm:
            if llm_feedback_format == "compact":
                from backend.evolution.compact_feedback import build_compact_llm_feedback

                previous = build_compact_llm_feedback(
                    list(measured.values()), list(failed.values()),
                    **({} if selection_metric == "f1_macro" else {"selection_metric": selection_metric}),
                )
                proposal_options["feedback_format"] = "compact"
            else:
                previous = build_llm_feedback(
                    list(measured.values()), list(failed.values()),
                    **({} if selection_metric == "f1_macro" else {"selection_metric": selection_metric}),
                )
            proposal_objective = " ".join((
                objective,
                "Recent evaluation results:",
                json.dumps(previous, sort_keys=True),
                "Suggest a different valid configuration.",
            ))
            proposals = generate_llm_offspring(llm_client, parents, proposal_objective, excluded_pipelines=[deepcopy(pipeline) for pipeline in [*[entry["pipeline"] for entry in [*measured.values(), *failed.values()]], *population]], **deadline_options, **proposal_options)

            lineage_seen = {pipeline_id(item) for item in population}
            for attempt in proposals["attempts"]:
                if "pipeline" not in attempt:
                    continue
                child = attempt["pipeline"]
                index = attempt["parent_index"]
                identifier = pipeline_id(child)
                status = (
                    "skipped_duplicate"
                    if (
                        attempt["status"] == "skipped_duplicate"
                        or identifier in lineage_seen
                    )
                    else "included"
                )
                lineage.append(build_lineage_event(
                    operator="llm",
                    parents=[parents[index]],
                    child=child,
                    parent_indices=[index],
                    status=status,
                ))
                lineage_seen.add(identifier)
            llm_attempts = proposals["attempts"]
            if guidance_schedule is not None:
                scheduled_llm_keys = {
                    _pipeline_key(item) for item in proposals["candidates"]
                }
            population = list({
                _pipeline_key(pipeline): pipeline
                for pipeline in [*population, *proposals["candidates"]]
            }.values())

        if allowed_pipeline_keys is not None and any(
            _pipeline_key(item) not in allowed_pipeline_keys for item in population
        ):
            raise ValueError("Generated population is outside the shared grid.")

        pending = [
            pipeline for pipeline in population
            if _pipeline_key(pipeline) not in measured
            and _pipeline_key(pipeline) not in failed
        ]

        if guidance_schedule is not None:
            admitted_pending = any(
                _pipeline_key(item) in scheduled_llm_keys for item in pending
            )
            if admitted_pending:
                pending.sort(
                    key=lambda item: _pipeline_key(item) not in scheduled_llm_keys
                )
            else:
                guidance_schedule["reserved_descendant_evaluations"] = 0
                guidance_schedule["evaluation_cap"] = (
                    None if max_evaluations is None
                    else max_evaluations - total_evaluations
                )

        if max_evaluations is not None:
            remaining = max_evaluations - total_evaluations
            if guidance_schedule is not None:
                remaining = guidance_schedule["evaluation_cap"]
            pending = pending[:remaining]

        new_evaluations = 0
        if pending:
            report = evaluate_population(
                pending,
                X,
                y,
                numeric_columns=numeric_columns,
                categorical_columns=categorical_columns,
                validation_fraction=validation_fraction,
                random_seed=random_seed,
                timeout_seconds=timeout_seconds,
                **deadline_options,
                **({} if selection_metric == "f1_macro" else {"selection_metric": selection_metric}),
            )
            new_evaluations = report.get(
                "attempted_evaluations", len(pending)
            )
            total_evaluations += new_evaluations
            for entry in report["ranked"]:
                measured[_pipeline_key(entry["pipeline"])] = entry
            for entry in report["failures"]:
                failed[_pipeline_key(entry["pipeline"])] = entry

        active = {
            "ranked": [
                measured[_pipeline_key(pipeline)]
                for pipeline in population
                if _pipeline_key(pipeline) in measured
            ],
            "failures": [
                failed[_pipeline_key(pipeline)]
                for pipeline in population
                if _pipeline_key(pipeline) in failed
            ],
        }
        active["ranked"].sort(
            key=lambda entry: entry["metrics"][selection_metric],
            reverse=True,
        )
        if (
            deadline_at is not None
            and perf_counter() >= deadline_at
            and not any(
                entry.get("converged") is True
                for entry in active["ranked"]
            )
        ):
            stop_reason = "search_timeout"
            break

        survivors = select_survivors(active, count=survivor_count, selection_metric=selection_metric)
        history.append({
            "generation": generation,
            "parents": deepcopy(parents),
            "llm_attempts": deepcopy(llm_attempts),
            **(
                {} if llm_feedback_format == "legacy"
                else {"llm_feedback_format": llm_feedback_format}
            ),
            **(
                {} if guidance_schedule is None
                else {"guidance_schedule": deepcopy(guidance_schedule)}
            ),
            "lineage": deepcopy(lineage),
            "candidate_pipelines": deepcopy(population),
            "new_evaluations": new_evaluations,
            "total_evaluations": total_evaluations,
            "population": deepcopy(active),
            "survivors": deepcopy(survivors),
        })

        if on_checkpoint is not None:
            on_checkpoint(deepcopy({
                "environment": deepcopy(search_environment),
                **(
                    {} if space_description is None
                    else {"search_space": deepcopy(space_description)}
                ),
                **(
                    {} if llm_scheduling == "legacy"
                    else {"llm_scheduling": llm_scheduling}
                ),
                **(
                    {} if llm_feedback_format == "legacy"
                    else {"llm_feedback_format": llm_feedback_format}
                ),
                **({} if selection_metric == "f1_macro" else {"selection_metric": selection_metric}),
                "completed_generations": generation,
                "history": history,
                "measured": list(measured.values()),
                "failed": list(failed.values()),
                "survivors": survivors,
                "next_parents": [
                    entry["pipeline"] for entry in survivors
                ],
                "total_evaluations": total_evaluations,
                "duration_seconds": elapsed_before + (perf_counter() - started),
            }))
        parents = [deepcopy(entry["pipeline"]) for entry in survivors]
        if deadline_at is not None and perf_counter() >= deadline_at:
            stop_reason = "search_timeout"
            break
        if (
            max_evaluations is not None
            and total_evaluations >= max_evaluations
        ):
            stop_reason = "max_evaluations"
            break

    if not survivors:
        raise TimeoutError(
            "Search time expired before an eligible result was available."
        )

    return {
        **(
            {} if space_description is None
            else {"search_space": deepcopy(space_description)}
        ),
        **(
            {} if llm_scheduling == "legacy"
            else {"llm_scheduling": llm_scheduling}
        ),
        **(
            {} if llm_feedback_format == "legacy"
            else {"llm_feedback_format": llm_feedback_format}
        ),
        **({} if selection_metric == "f1_macro" else {"selection_metric": selection_metric}),
        "best_pipeline": deepcopy(survivors[0]["pipeline"]),
        "survivors": deepcopy(survivors),
        "history": history,
        "total_evaluations": total_evaluations,
        "stop_reason": stop_reason,
        "duration_seconds": elapsed_before + (perf_counter() - started),
    }
