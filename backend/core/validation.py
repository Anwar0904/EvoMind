import json
from functools import lru_cache
from pathlib import Path

from jsonschema import Draft202012Validator, FormatChecker


SCHEMA_PATH = (
    Path(__file__).resolve().parents[2]
    / "contracts"
    / "experiment-request.v1.schema.json"
)


@lru_cache(maxsize=1)
def _get_experiment_validator() -> Draft202012Validator:
    """Load and check the trusted request schema once per process."""
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)

    return Draft202012Validator(
        schema,
        format_checker=FormatChecker(),
    )


def validate_experiment_request(payload: object) -> list[dict[str, str]]:
    """Return validation errors; an empty list means schema-valid."""
    errors = []

    for error in _get_experiment_validator().iter_errors(payload):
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