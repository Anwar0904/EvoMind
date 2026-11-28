from backend.evolution.checkpoint_provenance import validate_checkpoint_assessment
from backend.memory.assessment_records import verify_assessment_record
from backend.memory.storage import LocalMemoryStore
from backend.evolution.environment import validate_resume_environment
import json
from copy import deepcopy

import pandas as pd

from backend.evolution.checkpoints import validate_search_checkpoint
from backend.ml.fingerprints import fingerprint_classification_data


REQUIRED_SETTINGS = (
    "offspring_per_parent",
    "survivor_count",
    "max_generations",
    "numeric_columns",
    "categorical_columns",
    "validation_fraction",
    "random_seed",
    "timeout_seconds",
)
OPTIONAL_SETTINGS = {
    "selection_metric": "f1_macro",
    "crossover_per_pair": 0,
    "max_evaluations": None,
    "search_timeout_seconds": None,
    "search_space": None,
    "llm_scheduling": "legacy",
    "llm_feedback_format": "legacy",
}


def prepare_search_resume(
    checkpoint: dict,
    X: pd.DataFrame,
    y: pd.Series,
    *,
    initial_parents: list[dict],
    configuration: dict,
    assessment_store: LocalMemoryStore | None = None,
) -> dict:
    """Verify live inputs before returning independent saved state."""
    validate_search_checkpoint(checkpoint)
    if "assessment_reference" in checkpoint:
        if assessment_store is None:
            raise ValueError("Linked checkpoint resume requires an assessment_store.")
        source = validate_checkpoint_assessment(checkpoint, assessment_store)
        verify_assessment_record(source, X, y)
    validate_resume_environment(checkpoint["state"].get("environment"))
    saved = checkpoint["configuration"]

    for name in REQUIRED_SETTINGS:
        if name not in saved or name not in configuration:
            raise ValueError(f"Resume requires recorded setting: {name}")

    for name in (*REQUIRED_SETTINGS, *OPTIONAL_SETTINGS):
        default = OPTIONAL_SETTINGS.get(name)
        expected = saved.get(name, default)
        actual = configuration.get(name, default)
        if json.dumps(actual, sort_keys=True, allow_nan=False) != json.dumps(
            expected, sort_keys=True, allow_nan=False
        ):
            raise ValueError(f"Resume setting does not match checkpoint: {name}")

    if saved.get("llm_feedback_format", "legacy") != "legacy":
        raise ValueError("Compact-feedback LLM checkpoint resume is not supported yet.")
    if saved.get("llm_scheduling", "legacy") != "legacy":
        raise ValueError("Measured-feedback LLM checkpoint resume is not supported yet.")
    if saved.get("llm_enabled", False):
        raise ValueError("LLM checkpoint resume is not supported yet.")
    if any(
        generation["llm_attempts"]
        or any(event["operator"] == "llm" for event in generation["lineage"])
        for generation in checkpoint["state"]["history"]
    ):
        raise ValueError("LLM search history cannot use mutation-only resume.")

    fingerprints = saved.get("data_fingerprints")
    if not isinstance(fingerprints, dict) or "development" not in fingerprints:
        raise ValueError("Resume requires a development-data fingerprint.")
    actual_fingerprint = fingerprint_classification_data(X, y)
    if actual_fingerprint != fingerprints["development"]:
        raise ValueError("Development data does not match the checkpoint.")

    state = checkpoint["state"]
    if initial_parents != state["history"][0]["parents"]:
        raise ValueError("Initial parents do not match checkpoint history.")
    if state["completed_generations"] > configuration["max_generations"]:
        raise ValueError("Checkpoint exceeds the generation budget.")

    maximum = configuration.get("max_evaluations")
    if maximum is not None and state["total_evaluations"] > maximum:
        raise ValueError("Checkpoint exceeds the evaluation budget.")

    return deepcopy(state)
