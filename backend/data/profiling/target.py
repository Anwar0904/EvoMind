from __future__ import annotations

import numpy as np
import pandas as pd

from backend.ml.data_validation import validate_classification_inputs


def analyze_class_distribution(X: pd.DataFrame, y: pd.Series) -> dict:
    """Measure class frequencies for validated development inputs."""
    errors = validate_classification_inputs(X, y)
    if errors:
        raise ValueError(f"Invalid classification inputs: {errors}")

    counts = y.value_counts(sort=False)
    counts = counts[counts > 0]
    classes = []

    for label, count in counts.items():
        if isinstance(label, np.generic):
            label = label.item()
        classes.append({
            "label": label,
            "count": int(count),
            "percentage": 100.0 * int(count) / len(y),
        })

    smallest = int(counts.min())
    largest = int(counts.max())

    return {
        "problem_type": "classification",
        "target_type": "binary" if len(classes) == 2 else "multiclass",
        "row_count": len(y),
        "class_count": len(classes),
        "classes": classes,
        "smallest_class_count": smallest,
        "largest_class_count": largest,
        "largest_to_smallest_ratio": largest / smallest,
        "smallest_class_fraction": smallest / len(y),
    }
