from copy import deepcopy
import json
from math import isfinite
import multiprocessing as mp

from backend.evaluation.final import evaluate_final_classification
from backend.evaluation.provenance import verify_partition_fingerprints
from backend.evaluation.test_partition import DevelopmentTestSplit
from backend.ml.data_validation import (
    validate_classification_inputs,
    validate_feature_columns,
)
from backend.ml.validation import validate_pipeline


def _evaluate_final_child(
    connection,
    specification,
    partition,
    numeric_columns,
    categorical_columns,
):
    try:
        report = evaluate_final_classification(
            specification,
            partition,
            numeric_columns=numeric_columns,
            categorical_columns=categorical_columns,
        )
        json.dumps(report, allow_nan=False)
        connection.send({"status": "completed", "report": report})
    except Exception:
        connection.send({"status": "failed"})
    finally:
        connection.close()


def _stop_worker(process):
    if process.is_alive():
        process.terminate()
        process.join(2)
        if process.is_alive():
            process.kill()
            process.join()


def evaluate_final_with_timeout(
    specification: dict,
    partition: DevelopmentTestSplit,
    *,
    numeric_columns: list[str],
    categorical_columns: list[str],
    expected_fingerprints: dict,
    timeout_seconds: float,
) -> dict:
    """Verify inputs, fit on development rows, and score test rows once."""
    if (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, (int, float))
        or not isfinite(timeout_seconds)
        or timeout_seconds <= 0
    ):
        raise ValueError("Final evaluation timeout must be positive and finite.")
    if not isinstance(partition, DevelopmentTestSplit):
        raise ValueError("Expected separate development and test inputs.")
    specification = deepcopy(specification)
    if validate_pipeline(specification):
        raise ValueError("Invalid selected pipeline.")

    for X, y in (
        (partition.X_development, partition.y_development),
        (partition.X_test, partition.y_test),
    ):
        if validate_classification_inputs(X, y):
            raise ValueError("Invalid final evaluation partition.")
    if not partition.X_development.index.intersection(
        partition.X_test.index
    ).empty:
        raise ValueError("Development and test row identifiers overlap.")
    if not partition.y_test.isin(partition.y_development.unique()).all():
        raise ValueError("Test labels include a class absent from development.")

    numeric_columns = deepcopy(numeric_columns)
    categorical_columns = deepcopy(categorical_columns)
    if validate_feature_columns(
        partition.X_development,
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
    ):
        raise ValueError("Invalid final evaluation feature selection.")
    if any(
        name not in partition.X_test.columns
        for name in numeric_columns + categorical_columns
    ):
        raise ValueError("Selected test features are missing.")

    snapshot = DevelopmentTestSplit(
        X_development=partition.X_development.copy(deep=True),
        X_test=partition.X_test.copy(deep=True),
        y_development=partition.y_development.copy(deep=True),
        y_test=partition.y_test.copy(deep=True),
    )
    verify_partition_fingerprints(snapshot, deepcopy(expected_fingerprints))

    context = mp.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(
        target=_evaluate_final_child,
        args=(
            sender, specification, snapshot,
            numeric_columns, categorical_columns,
        ),
    )
    try:
        process.start()
        sender.close()
        process.join(timeout_seconds)
        if process.is_alive():
            _stop_worker(process)
            raise TimeoutError("Final evaluation exceeded its time limit.")
        if not receiver.poll():
            raise RuntimeError("Final worker exited without a result.")
        try:
            message = receiver.recv()
        except EOFError:
            raise RuntimeError("Final worker returned no usable result.") from None
        if not isinstance(message, dict) or message.get("status") != "completed":
            raise RuntimeError("Final evaluation could not complete.")
        report = message["report"]
        json.dumps(report, allow_nan=False)
        return deepcopy(report)
    finally:
        _stop_worker(process)
        receiver.close()
        sender.close()
        if process.exitcode is not None:
            process.close()
