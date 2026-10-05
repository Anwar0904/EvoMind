from __future__ import annotations

import pandas as pd

from backend.ml.data_validation import validate_feature_columns


def analyze_categorical_distributions(
    X: pd.DataFrame,
    *,
    categorical_columns: list[str],
    top_k: int = 10,
) -> dict:
    """Describe validated text features without changing input values."""
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer.")

    errors = validate_feature_columns(
        X,
        numeric_columns=[],
        categorical_columns=categorical_columns,
    )
    if errors:
        raise ValueError(f"Invalid categorical features: {errors}")

    columns = []
    for name in categorical_columns:
        observed = X[name].dropna()
        counts = observed.value_counts(sort=False)
        counts = counts[counts > 0]

        # Resolve frequency ties by category text for deterministic output.
        frequencies = sorted(
            ((str(label), int(count)) for label, count in counts.items()),
            key=lambda item: (-item[1], item[0]),
        )
        shown = frequencies[:top_k]
        shown_count = sum(count for _, count in shown)
        unique_count = len(frequencies)

        columns.append({
            "name": name,
            "observed_count": len(observed),
            "missing_count": int(X[name].isna().sum()),
            "unique_observed_count": unique_count,
            "unique_to_observed_ratio": unique_count / len(observed),
            "top_categories": [
                {
                    "value": label,
                    "count": count,
                    "percentage": 100.0 * count / len(observed),
                }
                for label, count in shown
            ],
            "remaining_category_count": unique_count - len(shown),
            "remaining_observed_count": len(observed) - shown_count,
        })

    return {
        "top_k": top_k,
        "percentage_denominator": "observed_values",
        "columns": columns,
    }
