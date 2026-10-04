"""Read-only attribution from complete recorded population-search histories."""
from copy import deepcopy
import json

from backend.agents.comparison_execution import memory_record_hash
from backend.evolution.lineage import pipeline_id
from backend.ml.validation import validate_pipeline


def build_llm_attribution(result: dict) -> dict:
    """Describe recorded proposal participation without claiming causality."""
    source = deepcopy(result)
    if not isinstance(source, dict):
        raise ValueError("Search result must be a dictionary.")
    json.dumps(source, allow_nan=False)
    history = source.get("history")
    if not isinstance(history, list):
        raise ValueError("Search history must be a list.")

    def count(value):
        if type(value) is not int or value < 0:
            raise ValueError("Evaluation counts must be nonnegative integers.")
        return value

    def identity(pipeline):
        if not isinstance(pipeline, dict) or validate_pipeline(pipeline):
            raise ValueError("History contains an invalid pipeline.")
        return pipeline_id(pipeline)

    total = count(source.get("total_evaluations"))
    outcomes = {}
    origins = {}
    ancestry = {}
    proposals = []
    previous_total = 0

    for position, entry in enumerate(history, 1):
        if (
            not isinstance(entry, dict)
            or type(entry.get("generation")) is not int
            or entry["generation"] != position
        ):
            raise ValueError("Attribution requires complete history starting at generation 1.")
        parents = entry.get("parents")
        candidates = entry.get("candidate_pipelines")
        attempts = entry.get("llm_attempts")
        events = entry.get("lineage")
        if any(not isinstance(items, list) for items in (
            parents, candidates, attempts, events
        )):
            raise ValueError("History requires parents, candidates, attempts and lineage.")
        parent_ids = [identity(pipeline) for pipeline in parents]
        candidate_ids = {identity(pipeline) for pipeline in candidates}
        if position == 1:
            for identifier in parent_ids:
                origins[identifier] = {
                    "operator": "initial_parent", "generation": 0,
                    "parent_ids": [],
                }
                ancestry[identifier] = set()

        admitted_llm = set()
        for event in events:
            if not isinstance(event, dict):
                raise ValueError("Lineage events must be dictionaries.")
            operator = event.get("operator")
            status = event.get("status")
            child = event.get("child_id")
            indices = event.get("parent_indices")
            event_parents = event.get("parent_ids")
            if operator not in ("retained", "mutation", "crossover", "llm"):
                raise ValueError("Unsupported lineage operator.")
            if status not in ("included", "skipped_duplicate"):
                raise ValueError("Unsupported lineage status.")
            if (
                not isinstance(indices, list)
                or any(type(i) is not int or not 0 <= i < len(parents) for i in indices)
                or event_parents != [parent_ids[i] for i in indices]
            ):
                raise ValueError("Lineage parent identities do not match history.")
            if status != "included":
                continue
            if child not in candidate_ids:
                raise ValueError("Included lineage child is absent from candidates.")
            if operator == "llm":
                admitted_llm.add(child)
            if child in origins:
                continue
            inherited = set()
            for parent in event_parents:
                inherited.update(ancestry.get(parent, set()))
            if operator == "llm":
                inherited.add(child)
            origins[child] = {
                "operator": operator, "generation": position,
                "parent_ids": deepcopy(event_parents),
            }
            ancestry[child] = inherited

        for index, attempt in enumerate(attempts):
            if not isinstance(attempt, dict):
                raise ValueError("Proposal attempts must be dictionaries.")
            status = attempt.get("status")
            if status not in ("proposed", "skipped_duplicate", "failed"):
                raise ValueError("Unsupported proposal status.")
            parent_index = attempt.get("parent_index")
            if type(parent_index) is not int or not 0 <= parent_index < len(parents):
                raise ValueError("Proposal parent index is invalid.")
            identifier = (
                identity(attempt["pipeline"]) if "pipeline" in attempt else None
            )
            if status != "failed" and identifier is None:
                raise ValueError("Successful proposal requires a pipeline.")
            if status == "skipped_duplicate" and identifier in admitted_llm:
                raise ValueError("Skipped proposal was incorrectly marked included.")
            admitted = status == "proposed" and identifier in admitted_llm
            if status == "proposed" and not admitted:
                raise ValueError("Proposed candidate lacks included LLM lineage.")
            proposals.append({
                "generation": position,
                "attempt_index": index,
                "parent_index": parent_index,
                "proposal_status": status,
                "pipeline_id": identifier,
                "admitted": admitted,
                "error_type": attempt.get("error_type"),
            })

        population = entry.get("population")
        if not isinstance(population, dict):
            raise ValueError("Recorded population must be a dictionary.")
        new_outcomes = 0
        for field, evaluation_status in (
            ("ranked", "completed"), ("failures", "failed")
        ):
            records = population.get(field)
            if not isinstance(records, list):
                raise ValueError("Population requires ranked and failures lists.")
            generation_ids = set()
            for record in records:
                if not isinstance(record, dict):
                    raise ValueError("Evaluation records must be dictionaries.")
                identifier = identity(record.get("pipeline"))
                if identifier not in candidate_ids or identifier in generation_ids:
                    raise ValueError("Evaluation identity is absent or duplicated.")
                generation_ids.add(identifier)
                if evaluation_status == "completed":
                    metrics = record.get("metrics")
                    score = metrics.get("f1_macro") if isinstance(metrics, dict) else None
                    if (
                        isinstance(score, bool) or not isinstance(score, (int, float))
                        or not 0 <= score <= 1
                        or type(record.get("converged")) is not bool
                    ):
                        raise ValueError("Recorded metrics or convergence are invalid.")
                if identifier in outcomes:
                    previous = outcomes[identifier]
                    if (
                        previous["status"] != evaluation_status
                        or memory_record_hash(previous["record"]) != memory_record_hash(record)
                    ):
                        raise ValueError("Cached evaluation changed across generations.")
                else:
                    outcomes[identifier] = {
                        "status": evaluation_status,
                        "first_generation": position,
                        "record": deepcopy(record),
                    }
                    new_outcomes += 1
        if new_outcomes != count(entry.get("new_evaluations")):
            raise ValueError("New evaluation count differs from recorded outcomes.")
        previous_total += new_outcomes
        if previous_total != count(entry.get("total_evaluations")):
            raise ValueError("Cumulative evaluation count differs from history.")

    if previous_total > total:
        raise ValueError("History exceeds the reported evaluation count.")

    for proposal in proposals:
        identifier = proposal["pipeline_id"]
        outcome = outcomes.get(identifier)
        proposal["evaluation_status"] = outcome["status"] if outcome else "not_recorded"
        proposal["first_evaluated_generation"] = (
            outcome["first_generation"] if outcome else None
        )
        proposal["evaluation_predates_proposal"] = (
            outcome["first_generation"] < proposal["generation"]
            if outcome else False
        )
        proposal["metrics"] = (
            deepcopy(outcome["record"].get("metrics")) if outcome else None
        )
        proposal["converged"] = (
            outcome["record"].get("converged") if outcome else None
        )
        proposal["evaluated_descendant_ids"] = sorted(
            child for child in outcomes
            if child != identifier and identifier in ancestry.get(child, set())
        ) if proposal["admitted"] else []

    winner = source.get("best_pipeline")
    winner_id = identity(winner) if winner is not None else None
    winner_outcome = outcomes.get(winner_id)
    return {
        "schema_version": "1.0",
        "source_sha256": memory_record_hash(source),
        "proposals": proposals,
        "recorded_unique_evaluations": len(outcomes),
        "reported_total_evaluations": total,
        "evaluations_outside_completed_history": total - previous_total,
        "winner": {
            "pipeline_id": winner_id,
            "origin": deepcopy(origins.get(winner_id)),
            "llm_ancestor_proposal_ids": sorted(ancestry.get(winner_id, set())),
            "metrics": (
                deepcopy(winner_outcome["record"].get("metrics"))
                if winner_outcome else None
            ),
            "evaluation_recorded": winner_outcome is not None,
        },
        "limitations": [
            "Lineage describes recorded provenance, not a causal treatment effect.",
            "First recorded introduction determines origin; rediscovery adds no ancestry.",
            "Missing outcomes are not labelled as completed or failed.",
            "Terminal work outside completed history remains unattributed.",
            "Resumed or incomplete generation histories require separate handling.",
            "Source hashing checks consistency and does not authenticate execution.",
        ],
    }
