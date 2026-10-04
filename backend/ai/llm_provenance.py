"""Collect requested LLM settings and observed runtime provenance."""

from datetime import datetime, timezone
import json
from math import isfinite
import re
from urllib.error import URLError
from urllib.request import Request, urlopen

from backend.ai.ollama import (
    OllamaClient,
    describe_ollama_configuration,
)
from backend.evolution.environment import current_search_environment
from backend.experiments.provenance import collect_code_provenance


def _model_metadata(payload, requested_model):
    if not isinstance(payload, dict) or not isinstance(
        payload.get("models"), list
    ):
        raise ValueError("Invalid Ollama model-list response.")

    # Ollama's untagged model names conventionally use the latest tag.
    final_component = requested_model.rsplit("/", 1)[-1]
    canonical = (
        requested_model
        if ":" in final_component
        else requested_model + ":latest"
    )
    names = {requested_model, canonical}
    matches = []
    for entry in payload["models"]:
        if not isinstance(entry, dict):
            raise ValueError("Invalid Ollama model entry.")
        if entry.get("name") in names or entry.get("model") in names:
            matches.append(entry)

    if not matches:
        return {
            "status": "model_not_found",
            "model_name": None,
            "digest": None,
            "details": None,
        }
    if len(matches) != 1:
        raise ValueError("Ambiguous Ollama model identity.")

    entry = matches[0]
    name = entry.get("name", entry.get("model"))
    digest = entry.get("digest")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Invalid installed model name.")
    if not isinstance(digest, str) or not re.fullmatch(
        r"[0-9a-fA-F]{64}", digest
    ):
        raise ValueError("Invalid installed model digest.")

    details = entry.get("details", {})
    if not isinstance(details, dict):
        raise ValueError("Invalid installed model details.")
    checked = {}
    for field in (
        "format", "family", "parameter_size", "quantization_level"
    ):
        value = details.get(field)
        if value is not None and not isinstance(value, str):
            raise ValueError("Invalid installed model detail.")
        checked[field] = value

    return {
        "status": "available",
        "model_name": name,
        "digest": digest,
        "details": checked,
    }


def collect_llm_runtime_provenance(
    client: OllamaClient,
    *,
    metadata_timeout_seconds: float = 5.0,
) -> dict:
    """Read model metadata without issuing a generation request."""
    configuration = describe_ollama_configuration(client)
    if (
        isinstance(metadata_timeout_seconds, bool)
        or not isinstance(metadata_timeout_seconds, (int, float))
        or not isfinite(metadata_timeout_seconds)
        or metadata_timeout_seconds <= 0
    ):
        raise ValueError("Metadata timeout must be positive and finite.")
    if not isinstance(client.base_url, str) or not client.base_url.strip():
        raise ValueError("Ollama base URL must be nonempty.")

    timeout = min(
        metadata_timeout_seconds, configuration["timeout_seconds"]
    )
    request = Request(
        client.base_url.rstrip("/") + "/api/tags",
        headers={"Accept": "application/json"},
        method="GET",
    )
    identity = {
        "status": "unavailable",
        "model_name": None,
        "digest": None,
        "details": None,
    }
    error_type = None
    try:
        with urlopen(request, timeout=timeout) as response:
            payload = json.load(response)
    except (URLError, TimeoutError, OSError) as exc:
        error_type = type(exc).__name__
    except (ValueError, UnicodeError) as exc:
        identity["status"] = "invalid_metadata"
        error_type = type(exc).__name__
    else:
        try:
            identity = _model_metadata(
                payload, configuration["model_requested"]
            )
        except (ValueError, TypeError) as exc:
            identity["status"] = "invalid_metadata"
            error_type = type(exc).__name__

    report = {
        "schema_version": "1.0",
        "collected_at": datetime.now(timezone.utc).isoformat(),
        "configuration": configuration,
        "model_identity": identity,
        "metadata_error_type": error_type,
        "metadata_timeout_seconds": timeout,
        "code": collect_code_provenance(),
        "environment": current_search_environment(),
        "limitations": [
            "Model identity is observed from the model-list endpoint.",
            "This snapshot does not attest which model served a later request.",
            "Unspecified generation settings use provider or model defaults.",
            "A dirty commit does not identify all executed source contents.",
            "Recorded settings and seeds do not guarantee identical responses.",
        ],
    }
    json.dumps(report, allow_nan=False)
    return report


def collect_provider_runtime_provenance(
    client,
    *,
    metadata_timeout_seconds: float = 5.0,
) -> dict:
    """Describe any supported provider without generating text."""
    from backend.ai.openai_client import OpenAIClient
    from backend.ai.anthropic_client import AnthropicClient
    from backend.ai.hosted_common import prepare_request

    if isinstance(client, OllamaClient):
        report = collect_llm_runtime_provenance(
            client, metadata_timeout_seconds=metadata_timeout_seconds,
        )
        report["configuration"]["schema_enforcement"] = "ollama_native_format"
        return report

    if isinstance(client, OpenAIClient):
        provider = "openai"
        endpoint = "responses"
    elif isinstance(client, AnthropicClient):
        provider = "anthropic"
        endpoint = "messages"
    else:
        raise ValueError("Unsupported LLM client.")

    prepare_request(client, "Validate client configuration", None, None)
    report = {
        "schema_version": "1.0",
        "collected_at": datetime.now(timezone.utc).isoformat(),
        "configuration": {
            "provider": provider,
            "model_requested": client.model,
            "timeout_seconds": client.timeout_seconds,
            "max_output_tokens_requested": client.max_output_tokens,
            "endpoint": endpoint,
            "schema_enforcement": "prompt_json_schema_and_local_validation",
            "unspecified_options": "provider_or_model_defaults",
            "automatic_retries": False,
            "stream": False,
        },
        "model_identity": {
            "status": "not_observed",
            "model_name": None,
            "digest": None,
            "details": None,
        },
        "metadata_error_type": None,
        "metadata_timeout_seconds": None,
        "code": collect_code_provenance(),
        "environment": current_search_environment(),
        "limitations": [
            "Hosted model identity is requested, not independently observed.",
            "API credentials are excluded from this report.",
            "Provider response usage and resolved model identity are not captured here.",
            "Hosted schemas are prompted and validated locally, not server-enforced.",
            "Unspecified settings use provider or model defaults.",
            "A dirty commit does not identify all executed source contents.",
            "This snapshot does not establish performance or generalization.",
        ],
    }
    json.dumps(report, allow_nan=False)
    return report
