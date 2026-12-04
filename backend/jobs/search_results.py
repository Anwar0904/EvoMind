"""Read-only, bounded projection of a completed development search report."""
import hashlib
import json
import math

from backend.jobs.csv_search import SearchRequest, read_json
from backend.ml.selection_metrics import METRICS, metric_direction


class ResultsNotReady(Exception):
    pass


def results(directory):
    def read(name):
        path = directory / name
        if path.is_symlink() or not path.is_file():
            raise ValueError('Unavailable record.')
        return read_json(path)

    state = read('status.json')
    if state['status'] != 'completed':
        raise ResultsNotReady()
    saved = read('request.json')
    request = SearchRequest.model_validate(saved['settings'])
    if (request.request_id != directory.name or state['job_id'] != directory.name
            or saved['dataset_id'] != state['dataset_id']):
        raise ValueError('Job identity mismatch.')
    report = read('report.json')
    task, metric = request.task, request.metric
    provenance = report['data_provenance']
    fits = report['actual_fit_evaluations']
    if (report['mode'] != f'bounded_csv_{task}_search'
            or report['strategy'] != request.strategy
            or report.get('selection_metric', 'f1_macro') != metric
            or provenance['source_sha256'] != request.source_sha256
            or provenance['target_column'] != request.target
            or report['reserved_test_evaluation'] != 'not_performed'
            or report['actual_model_calls'] != 0
            or state['actual_model_calls'] != 0
            or state['reserved_test_evaluation'] != 'not_performed'
            or type(fits) is not int or not 1 <= fits <= request.max_evaluations
            or state['actual_fit_evaluations'] != fits
            or report['controls']['max_evaluations'] != request.max_evaluations
            or report['controls']['timeout_seconds'] != request.fit_timeout
            or report['controls']['search_timeout_seconds'] != request.search_timeout
            or report.get('selection_direction', 'maximize') != metric_direction(metric)):
        raise ValueError('Report does not match submission.')
    numeric = (report['controls']['numeric_columns'] if task == 'classification'
               else provenance['numeric_columns'])
    if set(numeric) != set(request.numeric_columns):
        raise ValueError('Feature types do not match submission.')
    result = report['result']
    if task == 'regression':
        from backend.evaluation.regression_final import _validate
        _validate(report)
        entries = [(a, a['status']) for a in result['attempts']]
    else:
        from backend.evaluation.csv_final import _validate_csv_search_result
        _validate_csv_search_result(report)
        if request.strategy == 'random':
            entries = [(a, a['status']) for a in result['evaluations']]
        else:
            # Survivors recur in generations; display each measured pipeline once.
            entries = []
            for generation in result['history']:
                entries.extend((a, 'completed') for a in generation['population']['ranked'])
                entries.extend((a, 'failed') for a in generation['population']['failures'])
    rows, seen = [], {}
    for entry, status in entries:
        pipeline = entry['pipeline']
        encoded = json.dumps(pipeline, sort_keys=True, allow_nan=False)
        identifier = hashlib.sha256(encoded.encode()).hexdigest()
        metrics = None
        eligible = False
        if status == 'completed':
            metrics = {name: entry['metrics'][name] for name in METRICS[task]}
            for name, value in metrics.items():
                if (type(value) not in (int, float) or not math.isfinite(value)
                        or (task == 'classification' and not 0 <= value <= 1)
                        or (name in ('rmse', 'mae') and value < 0)
                        or (name == 'r2' and value > 1)):
                    raise ValueError('Invalid metrics.')
            eligible = task == 'regression' or entry.get('converged') is True
        elif status != 'failed':
            raise ValueError('Invalid candidate status.')
        row = dict(candidate_id=identifier, model=pipeline['model']['name'],
                   status=status, eligible=eligible, metrics=metrics,
                   selected=pipeline == result['best_pipeline'])
        if identifier in seen:
            if seen[identifier] != row:
                raise ValueError('Conflicting measurements.')
            continue
        seen[identifier] = row
        rows.append(row)
    if len(rows) != fits or sum(r['selected'] for r in rows) != 1:
        raise ValueError('Incomplete candidate accounting.')
    winner = next(r for r in rows if r['selected'])
    if not winner['eligible']:
        raise ValueError('Ineligible winner.')
    direction = metric_direction(metric)
    rows.sort(key=lambda r: (not r['eligible'],
              (r['metrics'][metric] * (1 if direction == 'minimize' else -1)) if r['eligible'] else 0,
              r['candidate_id']))
    return dict(job_id=directory.name, dataset_id=saved['dataset_id'], task=task,
                target=request.target, metric=metric, direction=direction,
                strategy=request.strategy, actual_fit_evaluations=fits,
                actual_model_calls=0, reserved_test_evaluation='not_performed',
                score_scope='validation', best=winner, candidates=rows)
