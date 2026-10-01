import platform
from importlib.metadata import version


MODEL_PACKAGES = (
    "scikit-learn",
    "numpy",
    "scipy",
    "pandas",
    "joblib",
)


def current_model_environment() -> dict:
    """Describe the Python and dependency versions used by a model."""
    return {
        "python": platform.python_version(),
        "packages": {
            name: version(name)
            for name in MODEL_PACKAGES
        },
    }
