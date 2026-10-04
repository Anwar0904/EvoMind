"""Normalize selected provider-reported metadata without retaining text."""

from copy import deepcopy
import json


TOKEN_FIELDS = {
    "ollama": (
        "prompt_eval_count",
        "eval_count",
    ),
    "openai": (
        "input_tokens",
        "output_tokens",
        "total_tokens",
        "input_tokens_details.cached_tokens",
        "input_tokens_details.cache_write_tokens",
        "output_tokens_details.reasoning_tokens",
    ),
    "anthropic": (
        "input_tokens",
        "output_tokens",
        "cache_creation_input_tokens",
        "cache_read_input_tokens",
        "cache_creation.ephemeral_5m_input_tokens",
        "cache_creation.ephemeral_1h_input_tokens",
        "output_tokens_details.thinking_tokens",
    ),
}
REQUIRED_COUNTS = {
    "ollama": ("prompt_eval_count", "eval_count"),
    "openai": ("input_tokens", "output_tokens", "total_tokens"),
    "anthropic": ("input_tokens", "output_tokens"),
}


def _lookup(mapping, path):
    value = mapping
    for key in path.split("."):
        if not isinstance(value, dict):
            return None, value is not None
        if key not in value:
            return None, False
        value = value[key]
    return value, False


def collect_response_metadata(provider: str, response: dict) -> dict:
    """Copy whitelisted fields; provider reports are not independent proof."""
    if provider not in TOKEN_FIELDS:
        raise ValueError("Unknown metadata provider.")
    if not isinstance(response, dict):
        raise ValueError("Response metadata requires a dictionary.")

    invalid = []
    model = response.get("model")
    if model is not None and (
        not isinstance(model, str) or not model.strip() or len(model) > 256
    ):
        invalid.append("model")
        model = None
    response_id = response.get("id")
    if response_id is not None and (
        not isinstance(response_id, str)
        or not response_id.strip()
        or len(response_id) > 256
    ):
        invalid.append("id")
        response_id = None

    usage = response if provider == "ollama" else response.get("usage")
    usage_container_invalid = usage is not None and not isinstance(usage, dict)
    if usage_container_invalid:
        invalid.append("usage")
    counts = {}
    invalid_counts = []
    for field in TOKEN_FIELDS[provider]:
        value, invalid_path = _lookup(usage, field)
        if invalid_path or (
            value is not None and (type(value) is not int or value < 0)
        ):
            invalid_counts.append(field)
            value = None
        counts[field] = value

    if invalid_counts or usage_container_invalid:
        usage_status = "invalid"
    elif all(counts[field] is not None for field in REQUIRED_COUNTS[provider]):
        usage_status = "available"
    elif any(value is not None for value in counts.values()):
        usage_status = "partial"
    else:
        usage_status = "unavailable"

    durations = {}
    if provider == "ollama":
        for field in (
            "total_duration", "load_duration",
            "prompt_eval_duration", "eval_duration",
        ):
            value = response.get(field)
            if value is not None and (type(value) is not int or value < 0):
                invalid.append(field)
                value = None
            durations[field] = value

    reason_field = {
        "openai": "status",
        "anthropic": "stop_reason",
        "ollama": "done_reason",
    }[provider]
    reason = response.get(reason_field)
    if reason is not None and (
        not isinstance(reason, str) or len(reason) > 128
    ):
        invalid.append(reason_field)
        reason = None

    report = {
        "provider": provider,
        "model_reported": model,
        "response_id": response_id,
        "completion_reason": reason,
        "usage_status": usage_status,
        "token_usage": counts,
        "invalid_token_fields": invalid_counts,
        "invalid_metadata_fields": invalid,
        "provider_duration_nanoseconds": durations,
        "identity_basis": "provider_reported",
        "dollar_cost": None,
    }
    json.dumps(report, allow_nan=False)
    return deepcopy(report)
