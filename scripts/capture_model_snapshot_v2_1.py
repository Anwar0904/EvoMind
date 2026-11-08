"""Metadata-only capture; requires a clean committed checkout."""
import argparse
import subprocess
from pathlib import Path

from backend.ai.ollama import OllamaClient
from backend.evaluation.model_snapshot_v2_1 import capture_snapshot, save_snapshot


ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='qwen2.5:3b')
    parser.add_argument('--num-ctx', type=int, default=8192)
    parser.add_argument('--num-predict', type=int, default=512)
    parser.add_argument('--seed', type=int, default=17)
    parser.add_argument('--temperature', type=float, default=0)
    parser.add_argument('--metadata-timeout', type=float, default=20)
    args = parser.parse_args(argv)
    if Path.cwd().resolve() != ROOT:
        raise SystemExit('STOP: Run from the EvoMind repository root.')
    status = subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=all'], text=True)
    if status.strip():
        raise SystemExit('STOP: Commit the tested update before metadata capture.')
    client = OllamaClient(model=args.model, timeout_seconds=300, generation_options={
        'temperature': args.temperature, 'seed': args.seed,
        'num_predict': args.num_predict, 'num_ctx': args.num_ctx})
    snapshot = capture_snapshot(client, metadata_timeout_seconds=args.metadata_timeout)
    code = snapshot['code']
    if code.get('git_metadata_status') != 'available' or code.get('working_tree_dirty') is not False:
        raise SystemExit('STOP: Clean code provenance unavailable; no receipt saved.')
    path = ROOT/'artifacts/evaluations/model_snapshots_v2_1'/(snapshot['snapshot_sha256']+'.json')
    save_snapshot(path, snapshot)
    print('Saved:', path)
    print('Model:', snapshot['model_identity']['model_name'])
    print('Digest:', snapshot['model_identity']['digest'])
    print('Ollama version:', snapshot['ollama_version'])
    print('Reported context:', snapshot['reported_context_length'])
    print('Requested context:', snapshot['requested_context_length'])
    print('Generation calls: 0 | fits: 0 | metadata requests: 4')
    print('Readiness NOT checked. No live study started.')


if __name__ == '__main__':
    main()
