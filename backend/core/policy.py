from dataclasses import dataclass

from backend.core.validation import validate_experiment_request


@dataclass(frozen=True)
class ResourcePolicy:
    """Configurable ceilings; defaults are for small development runs."""

    max_timeout_seconds: int = 300
    max_memory_limit_mb: int = 1024
    max_cpu_threads: int = 2

    def __post_init__(self):
        for name, value in vars(self).items():
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")


def validate_experiment_submission(
    payload: object,
    policy: ResourcePolicy,
) -> list[dict[str, str]]:
    """Check request structure, then requested resource ceilings."""
    errors = validate_experiment_request(payload)
    if errors:
        return errors

    ceilings = {
        "timeout_seconds": policy.max_timeout_seconds,
        "memory_limit_mb": policy.max_memory_limit_mb,
        "cpu_threads": policy.max_cpu_threads,
    }

    for field, maximum in ceilings.items():
        requested = payload["resource_limits"][field]
        if requested > maximum:
            errors.append({
                "path": f"$.resource_limits.{field}",
                "rule": "resource_ceiling",
                "message": (
                    f"Requested {requested}; allowed maximum is {maximum}."
                ),
            })

    return errors