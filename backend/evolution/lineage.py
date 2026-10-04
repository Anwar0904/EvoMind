import hashlib
import json
from copy import deepcopy

from backend.ml.validation import validate_pipeline


def pipeline_id(specification: dict) -> str:
    """Identify a validated configuration by its canonical JSON content."""
    if validate_pipeline(specification):
        raise ValueError("Cannot identify an invalid pipeline.")
    content = json.dumps(
        specification,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _changes(before: dict, after: dict, path: str = "$") -> list[dict]:
    changes = []
    for name in sorted(before):
        old, new = before[name], after[name]
        current = f"{path}.{name}"
        if (
            isinstance(old, dict) and isinstance(new, dict)
            and set(old) == set(new)
            and not (
                current == "$.model"
                and old.get("name") != new.get("name")
            )
        ):
            changes.extend(_changes(old, new, current))
        elif old != new:
            changes.append({
                "path": current,
                "before": deepcopy(old),
                "after": deepcopy(new),
            })
    return changes


def build_lineage_event(
    *,
    operator: str,
    parents: list[dict],
    child: dict,
    parent_indices: list[int],
    status: str,
    random_seed: int | None = None,
) -> dict:
    """Describe one actual production event and its deduplication outcome."""
    required = {"retained": 1, "mutation": 1, "crossover": 2, "llm": 1}
    if operator not in required:
        raise ValueError("Unknown lineage operator.")
    if len(parents) != required[operator]:
        raise ValueError("Incorrect number of parents for this operator.")
    if (
        len(parent_indices) != len(parents)
        or any(type(index) is not int or index < 0 for index in parent_indices)
    ):
        raise ValueError("Parent indices must be non-negative integers.")
    if status not in {"included", "skipped_duplicate"}:
        raise ValueError("Unknown lineage status.")
    if random_seed is not None and type(random_seed) is not int:
        raise ValueError("Lineage random_seed must be an integer or None.")

    parent_ids = [pipeline_id(parent) for parent in parents]
    child_id = pipeline_id(child)
    changes = []
    for identifier, parent in zip(parent_ids, parents):
        for change in _changes(parent, child):
            changes.append({"parent_id": identifier, **change})

    return {
        "operator": operator,
        "parent_ids": parent_ids,
        "parent_indices": list(parent_indices),
        "child_id": child_id,
        "status": status,
        "random_seed": random_seed,
        "changes": changes,
    }


def validate_generation_lineage(generation: dict) -> None:
    """Check recorded events against parent and child configurations."""
    if "lineage" not in generation:
        return
    if "candidate_pipelines" not in generation:
        raise ValueError("Lineage requires recorded candidate pipelines.")

    parents = generation["parents"]
    candidates = generation["candidate_pipelines"]
    candidate_ids = [pipeline_id(item) for item in candidates]
    if len(candidate_ids) != len(set(candidate_ids)):
        raise ValueError("Lineage candidate configurations must be unique.")
    children = dict(zip(candidate_ids, candidates))
    seen = set()
    included = []

    for event in generation["lineage"]:
        indices = event["parent_indices"]
        if any(
            type(index) is not int or not 0 <= index < len(parents)
            for index in indices
        ):
            raise ValueError("Lineage parent index is out of range.")
        sources = [parents[index] for index in indices]
        identifier = event["child_id"]
        if identifier not in children:
            raise ValueError("Lineage child configuration was not recorded.")
        child = children[identifier]
        status = "skipped_duplicate" if identifier in seen else "included"
        expected = build_lineage_event(
            operator=event["operator"],
            parents=sources,
            child=child,
            parent_indices=indices,
            status=status,
            random_seed=event["random_seed"],
        )
        if event != expected:
            raise ValueError("Lineage event does not match its configurations.")
        if event["operator"] == "retained":
            if identifier != expected["parent_ids"][0]:
                raise ValueError("Retained lineage must preserve its parent.")
        if event["operator"] == "mutation" and len(expected["changes"]) != 1:
            raise ValueError("Mutation lineage must change exactly one setting.")
        if status == "included":
            included.append(identifier)
        seen.add(identifier)

    if included != candidate_ids:
        raise ValueError("Lineage does not cover the recorded candidate order.")
