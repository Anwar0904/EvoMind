"""Initialize or execute ONE protocol-bound arm; no automatic retry."""
import argparse
import json
from pathlib import Path

from sklearn.model_selection import train_test_split
from backend.evaluation import model_bound_research_v2 as bound
from backend.evaluation import pure_random_v2 as pure
from backend.evaluation import model_snapshot_v2 as snapshot
from backend.evaluation import study_ledger as ledger_api
from backend.evolution.discovery_v2 import digest
from scripts import prepare_seven_arm_pilot_v2 as prep

ROOT = Path('artifacts/evaluations/seven_arm_execution_pilot_v2_v1')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'),
        object_pairs_hook=snapshot._pairs, parse_constant=snapshot._nonfinite)


def entries(protocol):
    return [(case, arm, case['plans'][arm]) for case in protocol['cases']
            for arm in case['execution_order']]


def ledger_root(root, arm):
    return Path(root)/('random' if arm == 'pure_random' else 'research')


def initialize(root=ROOT):
    root = Path(root)
    if root.exists():
        raise FileExistsError('Execution directory exists; never replace it')
    readiness = bound.load_readiness(Path('artifacts/evaluations/readiness_probes_v2'))
    protocol = prep.build_protocol(readiness)
    prep.save_protocol(root, protocol)
    items = entries(protocol)
    pure.create_ledger(root/'random', [p for _, arm, p in items if arm == 'pure_random'])
    bound.create_ledger(root/'research', [p for _, arm, p in items if arm != 'pure_random'])
    binding = dict(protocol_sha256=protocol['protocol_sha256'],
        ledgers={name: digest(ledger_api.StudyLedger(root/name).manifest)
                 for name in ('random', 'research')})
    ledger_api._write_exclusive(root/'binding.json', binding)
    return protocol


def load(root):
    root = Path(root)
    protocol = read(root/'protocol.json')
    if digest({k:v for k,v in protocol.items() if k != 'protocol_sha256'}) != protocol.get('protocol_sha256'):
        raise ValueError('Protocol hash differs')
    readiness = next(p['readiness'] for _, arm, p in entries(protocol) if arm != 'pure_random')
    if prep.build_protocol(readiness) != protocol:
        raise ValueError('Protocol, code, data, environment or controls changed')
    binding = read(root/'binding.json')
    expected = dict(protocol_sha256=protocol['protocol_sha256'], ledgers={})
    for name in ('random', 'research'):
        manifest = ledger_api.StudyLedger(root/name).manifest
        expected['ledgers'][name] = digest(manifest)
        planned = [p for _, arm, p in entries(protocol)
                   if ('random' if arm == 'pure_random' else 'research') == name]
        if manifest['configuration']['plans'] != planned:
            raise ValueError('Ledger plan order or membership differs')
    if binding != expected:
        raise ValueError('Ledger binding differs')
    return protocol


def marker(protocol, index, case, arm, plan):
    return dict(protocol_sha256=protocol['protocol_sha256'], index=index,
        case_id=case['case_id'], arm=arm, plan_sha256=plan['plan_sha256'])


def history(root, protocol):
    root = Path(root)
    ledgers = {name: ledger_api.StudyLedger(root/name) for name in ('random', 'research')}
    done = []
    gap = False
    for index, (case, arm, plan) in enumerate(entries(protocol)):
        dispatch = root/f'{index:03d}.dispatch.json'
        receipt = root/f'{index:03d}.receipt.json'
        ledger = ledgers['random' if arm == 'pure_random' else 'research']
        claim_path = ledger._path(plan['plan_sha256'], 'reservation')
        outcome_path = ledger._path(plan['plan_sha256'], 'outcome')
        if not dispatch.exists():
            gap = True
            if receipt.exists() or claim_path.exists() or outcome_path.exists():
                raise ValueError('Unscheduled receipt or ledger execution exists')
            continue
        if gap or read(dispatch) != marker(protocol, index, case, arm, plan):
            raise ValueError('Dispatch order or identity differs')
        if not receipt.exists():
            raise RuntimeError('Unfinished dispatch retained; inspect it, never retry automatically')
        claim, outcome = read(claim_path), read(outcome_path)
        expected = marker(protocol, index, case, arm, plan)
        expected['outcome'] = outcome
        expected['receipt_sha256'] = digest(expected)
        if read(receipt) != expected:
            raise ValueError('Receipt differs from saved ledger outcome')
        if (claim['manifest_sha256'] != ledger_api._hash(ledger.manifest)
            or claim['batch']['key'] != plan['plan_sha256']
            or outcome['reservation_sha256'] != ledger_api._hash(claim)
            or outcome['batch_key'] != plan['plan_sha256']
            or outcome['status'] not in ('completed', 'failed', 'inconclusive')):
            raise ValueError('Claim or outcome linkage differs')
        done.append(expected)
    return done


def run_next(root=ROOT):
    root = Path(root)
    protocol = load(root)
    lock = root/'runner.lock'
    lock.mkdir(exist_ok=False)
    # Keep this lock on ANY exception: an interrupted dispatch is not retried.
    done = history(root, protocol)
    items = entries(protocol)
    if len(done) == len(items):
        lock.rmdir()
        return {'status': 'all_scheduled_arms_finished'}
    index = len(done)
    case, arm, plan = items[index]
    dataset = prep.DATASETS[case['dataset_name']](as_frame=True)
    X, _, y, _ = train_test_split(dataset.data, dataset.target, test_size=.20,
        stratify=dataset.target, random_state=case['seed'])
    if prep.fingerprint_classification_data(X, y) != case['development']:
        raise ValueError('Development data differs before dispatch')
    ledger_api._write_exclusive(root/f'{index:03d}.dispatch.json',
        marker(protocol, index, case, arm, plan))
    execute = pure.execute_reserved if arm == 'pure_random' else bound.execute_reserved
    outcome = execute(ledger_root(root, arm), plan, X, y)
    receipt = marker(protocol, index, case, arm, plan)
    receipt['outcome'] = outcome
    receipt['receipt_sha256'] = digest(receipt)
    ledger_api._write_exclusive(root/f'{index:03d}.receipt.json', receipt)
    history(root, protocol)
    lock.rmdir()
    return receipt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('initialize', 'status', 'run-next'))
    args = parser.parse_args()
    if args.action == 'initialize':
        protocol = initialize()
        print('Prepared execution directory:', ROOT.resolve())
        print('Protocol SHA256:', protocol['protocol_sha256'])
        print('15 cases, 105 runs; ceilings 3150 fold fits and 60 generations.')
        print('Zero dispatched arms; no fits, metadata requests or generation.')
    elif args.action == 'status':
        protocol = load(ROOT)
        done = history(ROOT, protocol)
        print('Recorded arms:', len(done), '/', len(entries(protocol)))
        print('Runner lock present:', (ROOT/'runner.lock').exists())
        print('Failed/inconclusive:', sum(r['outcome']['status'] != 'completed' for r in done))
    else:
        print('Executing one bounded arm only; no automatic retry.', flush=True)
        print(json.dumps(run_next(), indent=2, sort_keys=True, allow_nan=False))


if __name__ == '__main__':
    main()
