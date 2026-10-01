import warnings
from sklearn.exceptions import ConvergenceWarning

import multiprocessing as mp
from multiprocessing.connection import Connection

import pandas as pd

from backend.evaluation.splitting import split_classification_data
from backend.experiments.runner import evaluate_classification_candidate


def _evaluate_child(
    connection: Connection,
    specification: dict,
    X: pd.DataFrame,
    y: pd.Series,
    numeric_columns: list[str],
    categorical_columns: list[str],
    validation_fraction: float,
    random_seed: int,
) -> None:
    """Evaluate trusted pipeline inputs inside a child process."""
    try:
        split = split_classification_data(
            X,
            y,
            validation_fraction=validation_fraction,
            random_seed=random_seed,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always', ConvergenceWarning)
            metrics = evaluate_classification_candidate(
                specification,
                split,
                numeric_columns=numeric_columns,
                categorical_columns=categorical_columns,
            )
        connection.send({
            "status": "completed",
            "metrics": metrics,
            "converged": not any(
                issubclass(warning.category, ConvergenceWarning)
                for warning in caught
            ),
            "warnings": [
                {
                    "category": warning.category.__name__,
                    "message": str(warning.message)[:500],
                }
                for warning in caught[:3]
            ],
        })
    except Exception:
        connection.send({"status": "failed"})
    finally:
        connection.close()


def evaluate_with_diagnostics(
    specification: dict,
    X: pd.DataFrame,
    y: pd.Series,
    *,
    numeric_columns: list[str],
    categorical_columns: list[str],
    validation_fraction: float,
    random_seed: int,
    timeout_seconds: float,
) -> dict:
    """Evaluate in a spawned process and stop it at the time limit."""
    if (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, (int, float))
        or not 0 < timeout_seconds < float("inf")
    ):
        raise ValueError("timeout_seconds must be a positive finite number.")

    context = mp.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(
        target=_evaluate_child,
        args=(
            sender,
            specification,
            X,
            y,
            numeric_columns,
            categorical_columns,
            validation_fraction,
            random_seed,
        ),
    )

    try:
        process.start()
        sender.close()
        process.join(timeout_seconds)

        if process.is_alive():
            process.terminate()
            process.join(2)
            if process.is_alive():
                process.kill()
                process.join()
            raise TimeoutError("Experiment worker exceeded its time limit.")

        if not receiver.poll():
            raise RuntimeError("Experiment worker exited without a result.")

        message = receiver.recv()
        if message.get("status") != "completed":
            raise RuntimeError("Experiment worker could not complete.")
        return {
            "metrics": message["metrics"],
            "converged": message["converged"],
            "warnings": message.get("warnings", []),
        }
    finally:
        if process.is_alive():
            process.terminate()
            process.join()
        receiver.close()
        sender.close()
        if process.exitcode is not None:
            process.close()


def evaluate_with_timeout(
    specification: dict,
    X: pd.DataFrame,
    y: pd.Series,
    *,
    numeric_columns: list[str],
    categorical_columns: list[str],
    validation_fraction: float,
    random_seed: int,
    timeout_seconds: float,
) -> dict[str, float]:
    """Return metrics from the timed worker."""
    result = evaluate_with_diagnostics(
        specification,
        X,
        y,
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
        validation_fraction=validation_fraction,
        random_seed=random_seed,
        timeout_seconds=timeout_seconds,
    )
    return result["metrics"]
