"""Supported validation objectives; test metrics never select the winner."""
METRICS = {"classification": ("f1_macro", "accuracy"), "regression": ("rmse", "mae", "r2")}
LABELS = {"f1_macro": "Macro-F1", "accuracy": "Accuracy", "rmse": "RMSE", "mae": "MAE", "r2": "R²"}


def resolve_metric(task, metric=None):
    if task not in METRICS:
        raise ValueError("Unsupported prediction task.")
    if metric is None:
        return METRICS[task][0]
    if not isinstance(metric, str) or metric not in METRICS[task]:
        raise ValueError(f"{task.title()} metric must be one of: {', '.join(METRICS[task])}.")
    return metric


def metric_direction(metric):
    if metric not in LABELS:
        raise ValueError("Unsupported selection metric.")
    return "minimize" if metric in ("rmse", "mae") else "maximize"


def regression_rank_key(entry, metric):
    import json
    score = entry["metrics"][metric]
    return (score if metric_direction(metric) == "minimize" else -score,
            json.dumps(entry["pipeline"], sort_keys=True, allow_nan=False))
