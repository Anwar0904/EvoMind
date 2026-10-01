import platform
from importlib.metadata import version

from backend.models.environment import current_model_environment


def current_search_environment() -> dict:
    """Describe runtime versions and platform used by a search."""
    environment = current_model_environment()
    environment["packages"]["jsonschema"] = version("jsonschema")
    environment["python_implementation"] = platform.python_implementation()
    environment["system"] = platform.system()
    environment["machine"] = platform.machine()
    return environment


def validate_resume_environment(recorded: object) -> None:
    """Reject missing or changed runtime information before resume."""
    if not isinstance(recorded, dict) or not recorded:
        raise ValueError("Checkpoint is missing its search environment.")

    if recorded != current_search_environment():
        raise ValueError(
            "Checkpoint environment differs from the current runtime. "
            "Start a new search in this environment."
        )
