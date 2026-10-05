from copy import deepcopy

from backend.agents.comparison_execution import memory_record_hash
from backend.evolution.random_search import random_search_candidates
from backend.ml.validation import validate_pipeline


def classification_search_space(
    reference: dict, *, forest_random_state: int = 42,
) -> dict:
    """Describe a bounded space shared by LR and random forest searches."""
    if (
        type(forest_random_state) is not int
        or not 0 <= forest_random_state <= 2**32 - 1
    ):
        raise ValueError("Forest seed must be an unsigned 32-bit integer.")
    if validate_pipeline(reference):
        raise ValueError("Invalid reference pipeline.")

    reference = deepcopy(reference)
    family = reference["model"]["name"]
    if family not in ("logistic_regression", "random_forest"):
        raise ValueError("Unsupported reference model family.")

    alternative = deepcopy(reference)
    if family == "logistic_regression":
        alternative["model"] = {
            "name": "random_forest",
            "hyperparameters": {
                "n_estimators": 100,
                "max_depth": None,
                "min_samples_leaf": 1,
                "max_features": "sqrt",
                "class_weight": None,
                "random_state": forest_random_state,
            },
        }
    else:
        if (
            reference["model"]["hyperparameters"]["random_state"]
            != forest_random_state
        ):
            raise ValueError("Reference forest seed differs from space seed.")
        alternative["model"] = {
            "name": "logistic_regression",
            "hyperparameters": {
                "C": 1.0,
                "max_iter": 5000,
                "class_weight": None,
            },
        }

    references = [reference, alternative]
    candidates = []
    seen = set()
    counts = {}
    for parent in references:
        current_family = parent["model"]["name"]
        counts[current_family] = 0
        for candidate in random_search_candidates(parent, random_seed=0):
            if validate_pipeline(candidate):
                raise ValueError("Search-space candidate failed validation.")
            identifier = memory_record_hash(candidate)
            if identifier in seen:
                continue
            seen.add(identifier)
            candidates.append(deepcopy(candidate))
            counts[current_family] += 1

    by_family = {
        parent["model"]["name"]: parent for parent in references
    }
    return {
        "schema_version": "1.0",
        "name": "logistic_regression_random_forest_grid_v1",
        "reference_pipelines": deepcopy(references),
        "candidates": candidates,
        "candidate_count": len(candidates),
        "family_counts": counts,
        "fixed_controls": {
            "logistic_max_iter": by_family[
                "logistic_regression"
            ]["model"]["hyperparameters"]["max_iter"],
            "forest_random_state": forest_random_state,
            "numeric_imputer": reference["preprocessing"]["numeric"]["imputer"],
            "categorical": deepcopy(reference["preprocessing"]["categorical"]),
        },
    }


def validate_classification_search_space(space: dict) -> dict:
    """Reject altered descriptors and return an independent canonical space."""
    if not isinstance(space, dict):
        raise ValueError("Search space must be a dictionary.")
    references = space.get("reference_pipelines")
    controls = space.get("fixed_controls")
    if (
        not isinstance(references, list) or len(references) != 2
        or not isinstance(controls, dict)
    ):
        raise ValueError("Incomplete classification search space.")
    expected = classification_search_space(
        references[0],
        forest_random_state=controls.get("forest_random_state"),
    )
    if memory_record_hash(space) != memory_record_hash(expected):
        raise ValueError("Search space differs from its declared grid.")
    return expected


def sample_classification_search_space(
    space: dict, *, random_seed: int,
) -> list[dict]:
    """Evaluate both references first, then shuffle without replacement."""
    from random import Random

    if type(random_seed) is not int or not 0 <= random_seed <= 2**32 - 1:
        raise ValueError("Sampling seed must be an unsigned 32-bit integer.")
    space = validate_classification_search_space(space)
    references = space["reference_pipelines"]
    reference_ids = {memory_record_hash(item) for item in references}
    remaining = [
        item for item in space["candidates"]
        if memory_record_hash(item) not in reference_ids
    ]
    Random(random_seed).shuffle(remaining)
    return deepcopy(references + remaining)


def describe_classification_search_space(space: dict) -> dict:
    """Record grid identity and controls without repeating every candidate."""
    space = validate_classification_search_space(space)
    return {
        key: deepcopy(value)
        for key, value in space.items() if key != "candidates"
    } | {"space_sha256": memory_record_hash(space)}


def constrain_classification_schema(schema: dict, space: dict) -> dict:
    """Intersect a response schema with compact shared-grid constraints."""
    from jsonschema import Draft202012Validator

    if not isinstance(schema, dict):
        raise ValueError("A response schema dictionary is required.")
    Draft202012Validator.check_schema(schema)
    space = validate_classification_search_space(space)
    branches = []
    for reference in space["reference_pipelines"]:
        family = reference["model"]["name"]
        members = [
            item["model"]["hyperparameters"]
            for item in space["candidates"]
            if item["model"]["name"] == family
        ]
        parameters = {}
        for name in reference["model"]["hyperparameters"]:
            values = []
            for member in members:
                if member[name] not in values:
                    values.append(deepcopy(member[name]))
            parameters[name] = {"enum": values}
        branches.append({
            "properties": {
                "name": {"const": family},
                "hyperparameters": {"properties": parameters},
            }
        })
    constraint = {
        "properties": {
            "preprocessing": {
                "properties": {
                    "numeric": {
                        "properties": {
                            "imputer": {
                                "const": space["fixed_controls"]["numeric_imputer"]
                            },
                            "scaler": {"enum": ["standard", "none"]},
                        }
                    },
                    "categorical": {
                        "const": deepcopy(space["fixed_controls"]["categorical"])
                    },
                }
            },
            "model": {"anyOf": branches},
        }
    }
    bounded = deepcopy(schema)
    bounded.setdefault("allOf", []).append(constraint)
    Draft202012Validator.check_schema(bounded)
    return bounded


def canonical_grid_candidate(candidate: dict, allowed_candidates: list[dict]) -> dict:
    """Return an independent declared grid member with equivalent JSON values."""
    if validate_pipeline(candidate):
        raise ValueError("The proposal is outside the benchmark grid.")
    for allowed in allowed_candidates:
        if candidate == allowed:
            if validate_pipeline(allowed):
                raise ValueError("Invalid canonical grid member.")
            return deepcopy(allowed)
    raise ValueError("The proposal is outside the benchmark grid.")


class ClassificationSpaceClient:
    """Apply shared-grid bounds to proposals from any compatible client."""

    def __init__(self, client, space: dict):
        if not callable(getattr(client, "generate", None)):
            raise ValueError("The client must provide generate.")
        self.client = client
        self.space = validate_classification_search_space(space)

    @property
    def remaining_calls(self):
        return getattr(self.client, "remaining_calls", None)

    def generate(self, prompt, *, schema=None, timeout_seconds=None):
        import json
        from jsonschema import Draft202012Validator

        bounded = constrain_classification_schema(schema, self.space)
        options = {"schema": bounded}
        if timeout_seconds is not None:
            options["timeout_seconds"] = timeout_seconds
        response = self.client.generate(prompt, **options)
        if not isinstance(response, str):
            raise ValueError("The model response must be a JSON string.")
        candidate = json.loads(response)
        validator = Draft202012Validator(bounded)
        if validate_pipeline(candidate) or not validator.is_valid(candidate):
            raise ValueError("Proposal violates shared search-space constraints.")
        canonical = canonical_grid_candidate(candidate, self.space["candidates"])
        if not validator.is_valid(canonical):
            raise ValueError("Proposal violates shared search-space constraints.")
        if memory_record_hash(candidate) == memory_record_hash(canonical):
            return response
        return json.dumps(canonical, sort_keys=True, allow_nan=False)


def validate_classification_space_description(description: dict) -> dict:
    """Rebuild a recorded grid and verify its identity and fixed controls."""
    if not isinstance(description, dict):
        raise ValueError("Search-space description must be a dictionary.")
    references = description.get("reference_pipelines")
    controls = description.get("fixed_controls")
    if (
        not isinstance(references, list) or len(references) != 2
        or not isinstance(controls, dict)
    ):
        raise ValueError("Incomplete search-space description.")
    space = classification_search_space(
        references[0],
        forest_random_state=controls.get("forest_random_state"),
    )
    expected = describe_classification_search_space(space)
    if memory_record_hash(description) != memory_record_hash(expected):
        raise ValueError("Recorded search-space identity does not match its grid.")
    return space
