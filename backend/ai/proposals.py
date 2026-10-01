from math import isfinite
import json

from backend.ai.interfaces import LLMClient
from backend.ml.validation import SCHEMA_PATH, validate_pipeline


def propose_pipeline(
    client: LLMClient,
    current_pipeline: dict,
    objective: str,
    *,
    timeout_seconds: float | None = None,
) -> dict:
    """Request a pipeline proposal and accept only schema-valid JSON."""
    if validate_pipeline(current_pipeline):
        raise ValueError("The current pipeline is invalid.")
    if not isinstance(objective, str) or not objective.strip():
        raise ValueError("An objective is required.")

    prompt = (
        "You are proposing a configuration for EvoMind.\n"
        "Return only one complete JSON object, with no Markdown or explanation.\n"
        "Keep schema_version 1.0, task_type classification, and model "
        "logistic_regression.\n"
        "Keep numeric imputer median, categorical imputer most_frequent, "
        "encoder one_hot, and handle_unknown ignore.\n"
        "You may change numeric scaler to standard or none; "
        "C to a positive number; max_iter to a positive integer; "
        "and class_weight to null or balanced.\n"
        f"Objective: {objective}\n"
        f"Current pipeline: {json.dumps(current_pipeline, sort_keys=True)}"
    )

    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    if timeout_seconds is None:
        response = client.generate(prompt, schema=schema)
    else:
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not isfinite(timeout_seconds)
            or timeout_seconds <= 0
        ):
            raise ValueError("timeout_seconds must be positive and finite.")
        response = client.generate(
            prompt, schema=schema, timeout_seconds=timeout_seconds
        )
    try:
        candidate = json.loads(response)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError("The model did not return valid JSON.") from exc

    errors = validate_pipeline(candidate)
    if errors:
        raise ValueError(f"The proposed pipeline is invalid: {errors}")

    return candidate
