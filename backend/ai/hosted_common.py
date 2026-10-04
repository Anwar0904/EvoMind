"""Shared validation and HTTP handling for hosted text providers."""

from copy import deepcopy
import json
from math import isfinite
from urllib.error import URLError
from urllib.request import Request, urlopen

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError


class HostedProviderError(RuntimeError):
    """A hosted request or response could not be accepted."""


def prepare_request(client, prompt, schema, timeout_seconds):
    if not isinstance(client.model, str) or not client.model.strip():
        raise ValueError("A model name is required.")
    if (
        not isinstance(client.api_key, str)
        or not client.api_key.strip()
        or any(character.isspace() for character in client.api_key)
    ):
        raise ValueError("A nonempty API key without whitespace is required.")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("A nonempty prompt is required.")
    if (
        type(client.max_output_tokens) is not int
        or not 1 <= client.max_output_tokens <= 8192
    ):
        raise ValueError("Output token limit must be between 1 and 8192.")

    limits = [client.timeout_seconds]
    if timeout_seconds is not None:
        limits.append(timeout_seconds)
    for limit in limits:
        if (
            isinstance(limit, bool)
            or not isinstance(limit, (int, float))
            or not isfinite(limit)
            or limit <= 0
        ):
            raise ValueError("Timeout must be positive and finite.")

    checked_schema = None
    if schema is not None:
        if not isinstance(schema, dict):
            raise ValueError("Schema must be a dictionary.")
        checked_schema = deepcopy(schema)
        try:
            serialized = json.dumps(checked_schema, allow_nan=False)
            Draft202012Validator.check_schema(checked_schema)
        except (ValueError, TypeError, SchemaError):
            raise ValueError("Invalid JSON response schema.") from None
        prompt = (
            prompt
            + "\nReturn only JSON matching the following JSON Schema. "
            + "Do not include Markdown fences or explanatory text.\n"
            + serialized
        )
    return prompt, checked_schema, min(limits)


def post_json(url, payload, headers, timeout_seconds):
    request = Request(
        url,
        data=json.dumps(payload, allow_nan=False).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout_seconds) as response:
            result = json.load(response)
    except TimeoutError:
        raise TimeoutError("Hosted provider request timed out.") from None
    except (URLError, OSError, ValueError):
        raise HostedProviderError("Hosted provider request failed.") from None
    if not isinstance(result, dict):
        raise HostedProviderError("Hosted provider returned an invalid response.")
    return result


def check_answer(answer, schema):
    if not isinstance(answer, str) or not answer.strip():
        raise HostedProviderError("Hosted provider returned no usable text.")
    if schema is not None:
        try:
            value = json.loads(answer)
            json.dumps(value, allow_nan=False)
            valid = Draft202012Validator(schema).is_valid(value)
        except (ValueError, TypeError):
            valid = False
        if not valid:
            raise HostedProviderError(
                "Hosted response did not match the requested JSON schema."
            )
    return answer
