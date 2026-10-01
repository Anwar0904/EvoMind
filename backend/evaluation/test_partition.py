from dataclasses import dataclass

import pandas as pd

from backend.evaluation.splitting import split_classification_data


@dataclass(frozen=True)
class DevelopmentTestSplit:
    X_development: pd.DataFrame
    X_test: pd.DataFrame
    y_development: pd.Series
    y_test: pd.Series


def reserve_classification_test_set(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    test_fraction: float = 0.2,
    random_seed: int = 42,
) -> DevelopmentTestSplit:
    """Reserve test rows before searching on independent development rows."""
    partition = split_classification_data(
        X,
        y,
        validation_fraction=test_fraction,
        random_seed=random_seed,
    )

    return DevelopmentTestSplit(
        X_development=partition.X_train.copy(),
        X_test=partition.X_validation.copy(),
        y_development=partition.y_train.copy(),
        y_test=partition.y_validation.copy(),
    )
