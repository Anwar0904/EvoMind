"""Prepare a development pilot; never execute search or provider requests."""
import json
import os
from pathlib import Path

from sklearn.datasets import load_iris, load_wine, load_breast_cancer
from sklearn.model_selection import train_test_split

from backend.evaluation import model_bound_research_v2 as bound
from backend.evaluation import pure_random_v2 as pure
from backend.evaluation.research_variants_v2 import VARIANTS
from backend.evolution.discovery_v2 import digest
from backend.ml.fingerprints import fingerprint_classification_data

DATASETS = {'iris': load_iris, 'wine': load_wine,
            'breast_cancer': load_breast_cancer}
SEEDS = (17, 23, 29, 31, 37)
ARMS = ('pure_random', *VARIANTS)
DEFAULT_ROOT = Path('artifacts/evaluations/seven_arm_development_pilot_v2')
COMPARISONS = (
    ('pool_with_feedback', 'pool_without_feedback'),
    ('proposal_with_feedback', 'proposal_without_feedback'),
    ('pool_with_feedback', 'random_selection'),
    ('proposal_with_feedback', 'evolution'),
    ('pool_with_feedback', 'pure_random'),
    ('proposal_with_feedback', 'pure_random'),
)


def build_protocol(readiness):
    code = bound._clean_code()
    cases = []
    for dataset_name, loader in DATASETS.items():
        dataset = loader(as_frame=True)
        for seed in SEEDS:
            X, holdout_X, y, holdout_y = train_test_split(
                dataset.data, dataset.target, test_size=.20,
                stratify=dataset.target, random_state=seed)
            controls = dict(numeric_columns=list(X.columns),
                categorical_columns=[], seed=seed, folds=3, max_fits=30,
                fit_timeout_seconds=30)
            plans = {'pure_random': pure.build_plan(
                X, y, timeout_seconds=600, **controls)}
            for arm in VARIANTS:
                plans[arm] = bound.build_plan(X, y, readiness=readiness,
                    variant=arm, timeout_seconds=600, max_calls=1,
                    pool_limit=10, **controls)
            development = fingerprint_classification_data(X, y)
            for arm, plan in plans.items():
                inner = plan if arm == 'pure_random' else plan['search_plan']
                if plan['code'] != code or inner['dataset'] != development:
                    raise ValueError('Code or development data differs across arms')
                if any(inner['controls'][k] != v for k, v in controls.items()):
                    raise ValueError('Shared search controls differ')
                timeout = (inner['controls']['timeout_seconds']
                    if arm == 'pure_random' else inner['timeout_seconds'])
                calls = 1 if arm.startswith(('pool_', 'proposal_')) else 0
                if timeout != 600 or plan['maximum_fits'] != 30 or plan['maximum_calls'] != calls:
                    raise ValueError('Arm ceilings differ from protocol')
                if digest({k: v for k, v in plan.items() if k != 'plan_sha256'}) != plan['plan_sha256']:
                    raise ValueError('Invalid arm plan hash')
            offset = len(cases) % len(ARMS)
            order = list(ARMS[offset:] + ARMS[:offset])
            cases.append(dict(case_id=f'{dataset_name}-seed-{seed}',
                dataset_name=dataset_name, seed=seed,
                development=development,
                holdout=fingerprint_classification_data(holdout_X, holdout_y),
                development_rows=len(X), holdout_rows=len(holdout_X),
                execution_order=order, plans=plans))
    if bound._clean_code() != code:
        raise ValueError('Code changed during preparation')
    hashes = [p['plan_sha256'] for c in cases for p in c['plans'].values()]
    if len(hashes) != 105 or len(set(hashes)) != 105:
        raise ValueError('Expected 105 unique plans')
    value = dict(protocol='seven-arm-development-pilot-v2/1.0', code=code,
        script_sha256=digest(Path(__file__).read_text(encoding='utf-8')),
        scope='exploratory_development_only', datasets=list(DATASETS),
        seeds=list(SEEDS), arms=list(ARMS), cases=cases,
        order_policy='cyclic_rotation_by_case_index',
        selection_metric='development_cross_validation_macro_f1',
        comparisons=[list(pair) for pair in COMPARISONS],
        analysis_policy='paired_descriptive_deltas_with_failures_retained; no confirmatory significance claim',
        holdout_policy='fingerprint_only; no training, scoring, or prompt exposure',
        failure_policy='retain failures and timeouts; never replace or silently exclude',
        maximum_fits=3150, maximum_calls=60,
        actual_fits=0, actual_calls=0, holdout_evaluations=0,
        ledgers_created=False, execution_enabled=False)
    value['protocol_sha256'] = digest(value)
    return value


def save_protocol(root, value):
    if digest({k: v for k, v in value.items() if k != 'protocol_sha256'}) != value.get('protocol_sha256'):
        raise ValueError('Invalid protocol hash')
    if value.get('execution_enabled') is not False or any(
        value.get(k) != 0 for k in ('actual_fits', 'actual_calls', 'holdout_evaluations')):
        raise ValueError('Preparation cannot claim execution')
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    path = root / 'protocol.json'
    with path.open('x', encoding='utf-8') as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    if json.loads(path.read_text(encoding='utf-8')) != value:
        raise ValueError('Protocol readback differs')
    return path


def main():
    if DEFAULT_ROOT.exists():
        raise SystemExit('STOP: Pilot directory exists; inspect it rather than replace it.')
    readiness = bound.load_readiness(Path('artifacts/evaluations/readiness_probes_v2'))
    value = build_protocol(readiness)
    path = save_protocol(DEFAULT_ROOT, value)
    print('Saved:', path.resolve())
    print('Protocol SHA256:', value['protocol_sha256'])
    print('Prepared: 15 cases, 105 runs; up to 3150 fold fits and 60 generations.')
    print('Actual fits: 0 | generation: 0 | held-out evaluations: 0')
    print('No execution ledger, provider request or live experiment started.')


if __name__ == '__main__':
    main()
