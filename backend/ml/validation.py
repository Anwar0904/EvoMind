import json
import math
from functools import lru_cache
from pathlib import Path

from jsonschema import Draft202012Validator


SCHEMA_PATH = (
    Path(__file__).resolve().parents[2]
    / "contracts"
    / "pipeline.v1.schema.json"
)


@lru_cache(maxsize=1)
def _get_pipeline_validator() -> Draft202012Validator:
    """Load and check the trusted pipeline schema once per process."""
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def _nonfinite_errors(value: object, path: str = "$") -> list[dict[str, str]]:
    """Find NaN and infinity in JSON-like input."""
    errors = []

    if isinstance(value, float) and not math.isfinite(value):
        errors.append({
            "path": path,
            "rule": "finite_number",
            "message": "Numeric values must be finite.",
        })
    elif isinstance(value, dict):
        for key, child in value.items():
            errors.extend(_nonfinite_errors(child, f"{path}.{key}"))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            errors.extend(_nonfinite_errors(child, f"{path}[{index}]"))

    return errors



def _specific_errors(error):
    """Expand model-choice errors using the matching model branch."""
    if error.validator != "oneOf" or not error.context:
        yield error
        return

    branches = error.validator_value
    instance = error.instance
    matching = []
    if isinstance(instance, dict):
        matching = [
            index
            for index, branch in enumerate(branches)
            if branch.get("properties", {}).get("name", {}).get("const")
            == instance.get("name")
            and "name" in instance
        ]

    contexts = error.context
    if len(matching) == 1:
        contexts = [
            child for child in contexts
            if child.schema_path and child.schema_path[0] == matching[0]
        ]

    if not contexts:
        yield error
        return

    for child in contexts:
        yield from _specific_errors(child)


def validate_pipeline(payload: object) -> list[dict[str, str]]:
    """Return validation errors; an empty list means configuration-valid."""
    errors = _nonfinite_errors(payload)
    if errors:
        return errors

    detailed_errors = (
        detail
        for error in _get_pipeline_validator().iter_errors(payload)
        for detail in _specific_errors(error)
    )
    for error in detailed_errors:
        path = "$"
        for part in error.absolute_path:
            path += f"[{part}]" if isinstance(part, int) else f".{part}"

        errors.append({
            "path": path,
            "rule": str(error.validator),
            "message": error.message,
        })

    return sorted(
        errors,
        key=lambda item: (item["path"], item["rule"], item["message"]),
    )