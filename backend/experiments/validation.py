import json
import math
import re
from datetime import datetime
from functools import lru_cache
from pathlib import Path

from jsonschema import Draft202012Validator, FormatChecker


SCHEMA_PATH = (
    Path(__file__).resolve().parents[2]
    / "contracts"
    / "experiment-result.v1.schema.json"
)

FORMAT_CHECKER = FormatChecker()


@FORMAT_CHECKER.checks("date-time")
def is_utc_timestamp(value: object) -> bool:
    """Accept calendar-valid UTC timestamps ending in Z."""
    if not isinstance(value, str):
        return True  # The schema's type check handles non-string values.

    pattern = r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z"
    if re.fullmatch(pattern, value) is None:
        return False

    try:
        datetime.fromisoformat(value[:-1] + "+00:00")
    except ValueError:
        return False

    return True


@lru_cache(maxsize=1)
def _get_result_validator() -> Draft202012Validator:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)

    return Draft202012Validator(
        schema,
        format_checker=FORMAT_CHECKER,
    )


def _finite_errors(
    value: object,
    path: str = "$",
) -> list[dict[str, str]]:
    errors = []

    if isinstance(value, float) and not math.isfinite(value):
        errors.append({
            "path": path,
            "rule": "finite_number",
            "message": "Numeric values must be finite.",
        })
    elif isinstance(value, dict):
        for key, child in value.items():
            errors.extend(_finite_errors(child, f"{path}.{key}"))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            errors.extend(_finite_errors(child, f"{path}[{index}]"))

    return errors


def validate_experiment_result(
    payload: object,
) -> list[dict[str, str]]:
    """Return errors, or an empty list for a valid result message."""
    errors = _finite_errors(payload)
    if errors:
        return errors

    for error in _get_result_validator().iter_errors(payload):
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