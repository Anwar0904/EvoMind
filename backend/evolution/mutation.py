from copy import deepcopy
from math import isfinite
from random import Random

from backend.evolution.classification_families import EXTRA_GRIDS
from backend.ml.validation import validate_pipeline


def generate_offspring(
    parent: dict,
    *,
    count: int,
    random_seed: int = 42,
    search_space: dict | None = None,
) -> list[dict]:
    """Generate distinct valid children by changing one parent setting."""
    if validate_pipeline(parent):
        raise ValueError("The parent pipeline is invalid.")
    if parent["model"]["name"] == "logistic_regression":
        if not isfinite(parent["model"]["hyperparameters"]["C"]):
            raise ValueError("The parent's C must be finite.")
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError("count must be a positive integer.")
    if isinstance(random_seed, bool) or not isinstance(random_seed, int):
        raise ValueError("random_seed must be an integer.")

    if parent["model"]["name"] == "logistic_regression":
        choices = (
            (("model", "hyperparameters", "C"), (0.01, 0.1, 1.0, 10.0, 100.0)),
            (("preprocessing", "numeric", "scaler"), ("standard", "none")),
            (("model", "hyperparameters", "class_weight"), (None, "balanced")),
        )
    elif parent["model"]["name"] == "random_forest":
        choices = (
            (("model", "hyperparameters", "n_estimators"), (50, 100, 200)),
            (("model", "hyperparameters", "max_depth"), (None, 4, 8, 16)),
            (("model", "hyperparameters", "min_samples_leaf"), (1, 2, 4)),
            (("model", "hyperparameters", "max_features"), ("sqrt", "log2", None)),
            (
                ("model", "hyperparameters", "class_weight"),
                (None, "balanced", "balanced_subsample"),
            ),
            (("preprocessing", "numeric", "scaler"), ("standard", "none")),
        )
    elif parent["model"]["name"] in EXTRA_GRIDS:
        choices = [
            (("model", "hyperparameters", key), values)
            for key, values in EXTRA_GRIDS[parent["model"]["name"]].items()
        ] + [(("preprocessing", "numeric", "scaler"), ("standard", "none"))]
    else:
        raise ValueError("Unsupported model for mutation.")
    children = []
    for path, values in choices:
        section, group, setting = path
        original = parent[section][group][setting]
        for value in values:
            if value == original:
                continue
            child = deepcopy(parent)
            child[section][group][setting] = value
            if validate_pipeline(child):
                raise ValueError("Generated offspring failed validation.")
            children.append(child)

    if search_space is not None:
        from backend.agents.comparison_execution import memory_record_hash
        from backend.evolution.search_space import validate_classification_search_space

        space = validate_classification_search_space(search_space)
        allowed = {
            memory_record_hash(item) for item in space["candidates"]
        }
        if memory_record_hash(parent) not in allowed:
            raise ValueError("Parent is outside the declared search space.")
        for alternative in space["reference_pipelines"]:
            if alternative["model"]["name"] == parent["model"]["name"]:
                continue
            switched = deepcopy(parent)
            switched["model"] = deepcopy(alternative["model"])
            if memory_record_hash(switched) not in allowed:
                raise ValueError("Model-family mutation is outside the search space.")
            children.append(switched)
        children = [
            child for child in children
            if memory_record_hash(child) in allowed
        ]

    if count > len(children):
        raise ValueError(
            f"Requested {count} children, but only {len(children)} "
            "distinct single-setting mutations are available."
        )

    Random(random_seed).shuffle(children)
    return children[:count]
