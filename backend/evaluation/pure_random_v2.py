"""Independent random search; no evolutionary operators or provider requests."""
import copy
import hashlib
import json
import math
import multiprocessing as mp
import random
import re
import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

from backend.evaluation import bounded_research_v2 as b
from backend.evaluation import model_snapshot_v2 as m
from backend.evaluation.fold_worker_v2 import evaluate_fold
from backend.evaluation.model_bound_research_v2 import _clean_code
from backend.evaluation.study_ledger import StudyLedger, _validate_manifest
from backend.evolution import discovery_v2 as d
from backend.ml.fingerprints import fingerprint_classification_data


POLICY = 'five_shared_warm_starts_then_uniform_unseen_permutation_v1'


def _hash(value, field):
    if not isinstance(value, dict) or d.digest({k:v for k,v in value.items() if k != field}) != value.get(field):
        raise ValueError('Invalid baseline evidence hash')


def _source_hash():
    names = ('backend/evaluation/pure_random_v2.py', 'backend/evaluation/fold_worker_v2.py',
             'backend/evaluation/model_bound_research_v2.py', 'backend/experiments/provenance.py',
             'backend/evolution/environment.py', 'backend/models/environment.py')
    return d.digest({name: hashlib.sha256((b.ROOT/name).read_bytes()).hexdigest() for name in names})


def _order(seed, grid):
    warm_rng = random.Random(seed)
    warm = [warm_rng.choice([s for s in grid if s['model'] == family])
            for family in sorted({s['model'] for s in grid})]
    warm_ids = {d.digest(s) for s in warm}
    unseen = [s for s in grid if d.digest(s) not in warm_ids]
    rng = random.Random(int(d.digest({'seed': seed, 'stream': 'pure_random'}), 16))
    rng.shuffle(unseen)
    return [d.digest(s) for s in warm+unseen]


def build_plan(X, y, *, numeric_columns, categorical_columns, seed=42, folds=3,
               max_fits=60, fit_timeout_seconds=30, timeout_seconds=600):
    inner = b.build_plan(X, y, variant='evolution', provider=None,
        numeric_columns=numeric_columns, categorical_columns=categorical_columns,
        seed=seed, folds=folds, max_fits=max_fits, max_calls=0,
        fit_timeout_seconds=fit_timeout_seconds, timeout_seconds=timeout_seconds)
    grid = d.search_space()
    value = dict(protocol='pure-random-v2/1.0', policy=POLICY, controls={
        'numeric_columns': copy.deepcopy(numeric_columns), 'categorical_columns': copy.deepcopy(categorical_columns),
        'seed': seed, 'folds': folds, 'max_fits': max_fits,
        'fit_timeout_seconds': fit_timeout_seconds, 'timeout_seconds': timeout_seconds},
        dataset=inner['dataset'], implementation_sha256=inner['implementation_sha256'],
        source_sha256=_source_hash(), code=_clean_code(), environment=m.current_search_environment(),
        space_sha256=d.digest(grid),
        candidate_order=_order(seed, grid), maximum_fits=max_fits, maximum_calls=0)
    value['plan_sha256'] = d.digest(value)
    return value


def _prepare(plan, X, y):
    _hash(plan, 'plan_sha256')
    if build_plan(X, y, **plan['controls']) != plan:
        raise ValueError('Baseline data, code, controls or random order changed')
    options = plan['controls']
    X, y = X.copy(deep=True), y.copy(deep=True)
    for name in options['numeric_columns']:
        X[name] = X[name].astype(float)
    for name in options['categorical_columns']:
        X[name] = X[name].astype(object).where(X[name].notna(), np.nan)
    splits = list(StratifiedKFold(options['folds'], shuffle=True,
                                 random_state=options['seed']).split(X, y))
    return X, y, splits


def _outcome(value):
    if not isinstance(value, dict):
        raise ValueError('Invalid fold outcome')
    if value.get('status') == 'completed':
        score, converged = value.get('score'), value.get('converged')
        if (type(score) not in (int, float) or not math.isfinite(score) or not 0 <= score <= 1 or
                type(converged) is not bool):
            raise ValueError('Invalid score or convergence flag')
        return {'status': 'completed', 'score': float(score), 'converged': converged}
    error = value.get('error_type')
    if value.get('status') == 'failed' and isinstance(error, str) and re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]{0,127}', error):
        return {'status': 'failed', 'error_type': error}
    raise ValueError('Invalid fold status')


def _record(spec, outcomes, folds, index):
    outcomes = [_outcome(value) for value in outcomes]
    eligible = len(outcomes) == folds and all(
        value['status'] == 'completed' and value['converged'] for value in outcomes)
    scores = [value['score'] for value in outcomes if value['status'] == 'completed']
    return dict(candidate_id=d.digest(spec), pipeline=copy.deepcopy(spec),
                origin='warm_start' if index < 5 else 'pure_random', parent_ids=[], generation=0,
                fold_attempts=len(outcomes), fold_results=outcomes,
                mean_f1=float(np.mean(scores)) if eligible else None,
                fold_std=float(np.std(scores, ddof=1)) if eligible else None)


def _winner(records):
    eligible = [r for r in records if r['mean_f1'] is not None]
    return copy.deepcopy(max(eligible, key=lambda r: (r['mean_f1'], r['candidate_id']))) if eligible else None


def _run(plan, X, y, deadline):
    X, y, splits = _prepare(plan, X, y)
    controls = plan['controls']
    folds, cap = controls['folds'], controls['max_fits']
    grid = {d.digest(spec): spec for spec in d.search_space()}
    records, fits, expired = [], 0, False
    for index, ident in enumerate(plan['candidate_order']):
        if time.monotonic() >= deadline:
            expired = True
            break
        if fits+folds > cap:
            break
        spec, outcomes = grid[ident], []
        template = d.build(spec, controls['numeric_columns'], controls['categorical_columns'], controls['seed'])
        for train, valid in splits:
            remaining = deadline-time.monotonic()
            if remaining <= 0:
                expired = True
                break
            fits += 1
            try:
                value = evaluate_fold(template, X.iloc[train], y.iloc[train], X.iloc[valid], y.iloc[valid],
                                      timeout_seconds=min(controls['fit_timeout_seconds'], remaining))
            except Exception as error:
                value = {'status': 'failed', 'error_type': type(error).__name__}
            outcomes.append(_outcome(value))
        if outcomes:
            records.append(_record(spec, outcomes, folds, index))
        if expired:
            break
    result = dict(protocol='pure-random-result-v2/1.0', policy=POLICY, plan_sha256=plan['plan_sha256'],
        dataset=fingerprint_classification_data(X, y), space_sha256=plan['space_sha256'],
        fold_sha256=d.digest([[train.tolist(), valid.tolist()] for train, valid in splits]),
        actual_fits=fits, actual_calls=0, records=records, best=_winner(records),
        stop_reason='deadline_exhausted' if expired or time.monotonic() >= deadline else (
            'space_exhausted' if len(records) == len(grid) else 'fit_budget_exhausted'))
    result['result_sha256'] = d.digest(result)
    return result


def validate_result(result, plan, X, y):
    try:
        _hash(result, 'result_sha256')
        X, y, splits = _prepare(plan, X, y)
        if (result['protocol'] != 'pure-random-result-v2/1.0' or result['policy'] != POLICY or
                result['plan_sha256'] != plan['plan_sha256'] or result['dataset'] != fingerprint_classification_data(X, y) or
                result['space_sha256'] != plan['space_sha256'] or result['fold_sha256'] != d.digest([
                    [a.tolist(), b.tolist()] for a, b in splits]) or type(result['actual_calls']) is not int or result['actual_calls'] != 0):
            raise ValueError('Baseline context or provider count mismatch')
        records, folds = result['records'], plan['controls']['folds']
        grid = {d.digest(spec): spec for spec in d.search_space()}
        if not isinstance(records, list) or len(records) > len(grid):
            raise ValueError('Invalid baseline records')
        fits = 0
        for index, record in enumerate(records):
            ident = plan['candidate_order'][index]
            outcomes = record['fold_results']
            if not isinstance(outcomes, list) or not 1 <= len(outcomes) <= folds:
                raise ValueError('Invalid fold accounting')
            if len(outcomes) < folds and (index != len(records)-1 or result['stop_reason'] != 'deadline_exhausted'):
                raise ValueError('Unexplained partial evaluation')
            if d.encode(record) != d.encode(_record(grid[ident], outcomes, folds, index)):
                raise ValueError('Random order, lineage or score summary mismatch')
            fits += len(outcomes)
        cap = plan['maximum_fits']
        if type(result['actual_fits']) is not int or result['actual_fits'] != fits or fits > cap:
            raise ValueError('False baseline fit count')
        if d.encode(result['best']) != d.encode(_winner(records)):
            raise ValueError('False baseline winner')
        reason = result['stop_reason']
        if (reason not in {'deadline_exhausted', 'fit_budget_exhausted', 'space_exhausted'} or
                (reason == 'space_exhausted' and len(records) != len(grid)) or
                (reason == 'fit_budget_exhausted' and (len(records) == len(grid) or fits+folds <= cap))):
            raise ValueError('False stopping reason')
        return True
    except (KeyError, TypeError, IndexError, OverflowError) as error:
        raise ValueError('Malformed baseline result') from error


def create_ledger(root, plans):
    if not isinstance(plans, list) or not plans:
        raise ValueError('A finite baseline plan list is required')
    for plan in plans:
        _hash(plan, 'plan_sha256')
        if (plan['protocol'] != 'pure-random-v2/1.0' or plan['maximum_calls'] != 0 or
                plan['source_sha256'] != _source_hash() or plan['code'] != _clean_code() or
                plan['environment'] != m.current_search_environment() or
                plan['implementation_sha256'] != b.implementation_hash() or
                plan['candidate_order'] != _order(plan['controls']['seed'], d.search_space()) or
                plan['maximum_fits'] != plan['controls']['max_fits']):
            raise ValueError('Invalid or changed baseline plan')
    manifest = dict(schema_version='1.0', study_id='pure-random-v2', configuration={'plans': copy.deepcopy(plans)},
        batches=[{'key': v['plan_sha256'], 'fits': v['maximum_fits'], 'calls': 0} for v in plans],
        total_fit_cap=sum(v['maximum_fits'] for v in plans), total_call_cap=0)
    _validate_manifest(manifest)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    return StudyLedger.create(root, manifest)


def _child(path, plan, X, y, deadline):
    try:
        result = _run(plan, X, y, deadline)
        validate_result(result, plan, X, y)
        message = {'status': 'completed', 'result': result}
    except Exception as error:
        message = {'status': 'worker_error', 'error_type': type(error).__name__}
    b._write(path, message)


def _execute(path, plan, X, y, *, worker=_child):
    deadline = time.monotonic()+plan['controls']['timeout_seconds']
    process = mp.get_context('spawn').Process(target=worker, args=(path, plan, X, y, deadline), daemon=False)
    try:
        process.start()
        process.join(max(0, deadline-time.monotonic()))
        if process.is_alive():
            return {'status': 'timed_out'}
        if not Path(path).is_file():
            return {'status': 'worker_exited_without_result'}
        return json.loads(Path(path).read_text(encoding='utf-8'), object_pairs_hook=m._pairs, parse_constant=m._nonfinite)
    finally:
        if process.pid is not None:
            if process.is_alive():
                process.terminate()
                process.join(2)
            if process.is_alive():
                process.kill()
                process.join(2)
            if process.is_alive():
                raise RuntimeError('Worker cleanup failed; reservation retained')
            process.close()


def execute_reserved(root, plan, X, y):
    _prepare(plan, X, y)
    ledger = StudyLedger(root)
    if ledger.manifest['study_id'] != 'pure-random-v2' or plan not in ledger.manifest['configuration']['plans']:
        raise ValueError('Baseline plan not in ledger')
    claim = ledger.reserve(plan['plan_sha256'])
    path = Path(root)/(plan['plan_sha256']+'.worker.json')
    try:
        message = _execute(path, plan, X, y)
        if message.get('status') != 'completed':
            return ledger.record_outcome(claim, status='inconclusive', evidence=message)
        result = message['result']
        validate_result(result, plan, X, y)
        return ledger.record_outcome(claim, status='completed', actual_fits=result['actual_fits'], actual_calls=0,
            evidence={'result_sha256': result['result_sha256'], 'worker_file': path.name})
    except Exception as error:
        return ledger.record_outcome(claim, status='failed', evidence={'error_type': type(error).__name__})
