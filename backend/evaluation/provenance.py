from sklearn.pipeline import Pipeline

from backend.evaluation.final import (
    evaluate_final_classification,
    evaluate_final_classification_with_model,
)
from backend.evaluation.test_partition import DevelopmentTestSplit
from backend.evolution.records import validate_search_record
from backend.ml.fingerprints import fingerprint_classification_data


def fingerprint_partitions(partition: DevelopmentTestSplit) -> dict:
    """Describe the ordered development and reserved test inputs."""
    return {
        "development": fingerprint_classification_data(
            partition.X_development, partition.y_development
        ),
        "test": fingerprint_classification_data(
            partition.X_test, partition.y_test
        ),
    }


def verify_partition_fingerprints(
    partition: DevelopmentTestSplit,
    expected: dict,
) -> None:
    """Reject data that differs from the recorded partition fingerprints."""
    if not isinstance(expected, dict) or set(expected) != {"development", "test"}:
        raise ValueError("Development and test fingerprints are required.")

    actual = fingerprint_partitions(partition)
    for name in ("development", "test"):
        if actual[name] != expected[name]:
            raise ValueError(f"{name} data fingerprint does not match.")


def evaluate_verified_final_classification(
    search_record: dict,
    partition: DevelopmentTestSplit,
    *,
    numeric_columns: list[str],
    categorical_columns: list[str],
) -> dict:
    """Verify recorded inputs before fitting and scoring the selected pipeline."""
    validate_search_record(search_record)
    expected = search_record["configuration"].get("data_fingerprints")
    verify_partition_fingerprints(partition, expected)

    return evaluate_final_classification(
        search_record["result"]["best_pipeline"],
        partition,
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
    )


def evaluate_verified_final_classification_with_model(
    search_record: dict,
    partition: DevelopmentTestSplit,
    *,
    numeric_columns: list[str],
    categorical_columns: list[str],
) -> tuple[dict, Pipeline]:
    """Verify recorded data and return the final report and fitted model."""
    validate_search_record(search_record)
    expected = search_record["configuration"].get("data_fingerprints")
    verify_partition_fingerprints(partition, expected)

    return evaluate_final_classification_with_model(
        search_record["result"]["best_pipeline"],
        partition,
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
    )
