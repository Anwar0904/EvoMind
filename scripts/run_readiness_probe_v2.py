"""Run one reserved live Ollama readiness probe; no fits and no retries."""
import argparse
import json
from pathlib import Path

from backend.evaluation import model_snapshot_v2 as m
from backend.evaluation.readiness_probe_v2 import prepare_probe, run_reserved


DEFAULT_SNAPSHOT = 'artifacts/evaluations/model_snapshots_v2/18936004ac86ed2c75fe76e0ec6fd6bfd461eafc26274202164362eec9024ebc.json'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', default=DEFAULT_SNAPSHOT)
    parser.add_argument('--mode', choices=('pool', 'proposal'), default='pool')
    args = parser.parse_args(argv)
    if Path.cwd().resolve() != m.ROOT:
        raise SystemExit('STOP: Run from the repository root.')
    snapshot = json.loads(Path(args.snapshot).read_text(), object_pairs_hook=m._pairs, parse_constant=m._nonfinite)
    plan = prepare_probe(snapshot, mode=args.mode)
    root = m.ROOT/'artifacts/evaluations/readiness_probes_v2'/('initial_'+args.mode+'_v1')
    print('One generation attempt reserved; zero fits; no automatic retry.', flush=True)
    print('Synthetic fixture only. This does not test an LLM performance advantage.', flush=True)
    outcome = run_reserved(root, plan)
    print(json.dumps(outcome, indent=2))
    print('Saved probe directory:', root)
    if (root/'receipt.json').is_file():
        receipt = json.loads((root/'receipt.json').read_text())
        print('Probe status:', receipt['status'])
        print('Reason:', receipt['reason'])
        print('Provider metadata:', json.dumps(receipt['provider_response_metadata'], indent=2))
    print('No GitHub push performed.')


if __name__ == '__main__':
    main()
