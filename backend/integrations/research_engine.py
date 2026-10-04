from __future__ import annotations

from pathlib import Path

import pandas as pd

from backend.data.profiling.profile import profile_dataset


class ResearchEngineIntegrationError(RuntimeError):
    """Raised when Web/System data cannot be analyzed safely."""


def profile_csv_dataset(
    path: str | Path,
) -> dict:
    """
    Load a stored CSV artifact and analyze it using the existing
    EvoMind research profiling engine.

    This adapter does not modify the dataset and does not expose
    the underlying filesystem path in its result.
    """
    csv_path = Path(path)

    if not csv_path.is_file():
        raise ResearchEngineIntegrationError("Dataset artifact is unavailable.")

    try:
        dataframe = pd.read_csv(csv_path)

    except (
        UnicodeDecodeError,
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
    ) as exc:
        raise ResearchEngineIntegrationError(
            "Dataset artifact could not be read as a valid CSV."
        ) from exc

    try:
        return profile_dataset(dataframe)

    except (TypeError, ValueError) as exc:
        raise ResearchEngineIntegrationError(f"Dataset analysis failed: {exc}") from exc
