"""Initialize the development-study ledger without generation or model fits."""
import argparse
import hashlib
import json
from pathlib import Path

from backend.evaluation.study_inputs import (
    collect_study_dataset, collect_study_runtime,
)
from backend.evaluation.study_ledger import StudyLedger
from backend.experiments.provenance import collect_code_provenance
from scripts.benchmark_llm_search_ablation import (
    parse_args as benchmark_args, study_benchmark_controls,
)

DATASETS = ("iris", "wine", "breast_cancer")
SEEDS = (101, 103, 107, 109, 113)
DEFAULT_ROOT = Path("artifacts/evaluations/llm_guidance_development_v1")
PROTOCOL_PATH = Path(
    "research/experiments/llm_guidance_development_protocol_v1.md"
)
READINESS_PATH = Path(
    "artifacts/evaluations/llm_readiness/development_protocol_v1_context.json"
)


def development_study_args(dataset):
    if dataset not in DATASETS:
        raise ValueError("Dataset is outside the development protocol.")
    return benchmark_args([
        "--datasets", dataset,
        "--seeds", *map(str, SEEDS),
        "--search-space", "mixed",
        "--llm-scheduling", "after_measured_feedback",
        "--llm-feedback-format", "compact",
        "--max-evaluations", "16",
        "--total-max-evaluations", "240",
        "--max-llm-calls", "2",
        "--total-max-llm-calls", "10",
        "--provider", "ollama",
        "--model", "qwen2.5:3b",
        "--timeout", "300",
        "--generation-options",
        '{"temperature":0,"seed":17,"num_predict":512,"num_ctx":8192}',
        "--duplicate-policy", "unique_features",
    ])


def initialize_study(root=DEFAULT_ROOT):
    root = Path(root)
    if (root / "manifest.json").exists():
        raise FileExistsError("Study manifest already exists; initialization blocked.")
    provenance = collect_code_provenance()
    if (
        provenance["git_metadata_status"] != "available"
        or provenance["working_tree_dirty"] is not False
    ):
        raise ValueError("Initialize from a clean, committed checkout.")

    protocol_bytes = PROTOCOL_PATH.read_bytes()
    if (
        b"num_ctx=8192" not in protocol_bytes
        or b"## Context amendment v1" not in protocol_bytes
    ):
        raise ValueError("The context amendment is required.")
    readiness_bytes = READINESS_PATH.read_bytes()
    readiness = json.loads(readiness_bytes)
    options = readiness.get("request", {}).get("options", {})
    provider_result = readiness.get("provider_result", {})
    if (
        readiness.get("status") != "verified"
        or readiness.get("actual_fits") != 0
        or readiness.get("generation_call_allowance_consumed") != 1
        or readiness.get("expected_input_tokens") != 4139
        or provider_result.get("prompt_eval_count") != 4139
        or provider_result.get("eval_count") != 1
        or provider_result.get("done") is not True
        or options.get("num_ctx") != 8192
        or options.get("num_predict") != 1
    ):
        raise ValueError("The verified bounded readiness receipt is required.")

    # Prior outcomes cannot become unreported trials of the new-seed matrix.
    previous_root = Path("artifacts/evaluations/multidataset_llm_ablations")
    for name in DATASETS:
        for seed in SEEDS:
            if any(previous_root.glob(f"*/{name}-seed-{seed}.json")):
                raise ValueError("A planned dataset/seed has an existing benchmark case.")

    args = development_study_args(DATASETS[0])
    runtime = collect_study_runtime(args)
    if runtime["template_sha256"] != readiness.get("template_sha256"):
        raise ValueError("Model template differs from the readiness check.")
    if runtime["system_sha256"] != hashlib.sha256(
        "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
        .encode("utf-8")
    ).hexdigest():
        raise ValueError("Model system text differs from the audited text.")

    datasets = {
        name: collect_study_dataset(development_study_args(name), name)
        for name in DATASETS
    }
    manifest = {
        "schema_version": "1.0",
        "study_id": "llm_guidance_development_protocol_v1",
        "configuration": {
            "benchmark_controls": study_benchmark_controls(args),
            "code_provenance": provenance,
            "protocol_sha256": hashlib.sha256(protocol_bytes).hexdigest(),
            "readiness_sha256": hashlib.sha256(readiness_bytes).hexdigest(),
            "provider_runtime": runtime,
            "datasets": datasets,
            "readiness_generation_calls": 1,
            "accounting_scope": "retained_local_ledger_and_configured_runner",
        },
        "batches": [
            {"key": name, "fits": 240, "calls": 10} for name in DATASETS
        ],
        "total_fit_cap": 720,
        "total_call_cap": 30,
    }
    return StudyLedger.create(root, manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger-root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    ledger = initialize_study(args.ledger_root)
    print("Saved:", ledger.root / "manifest.json")
    print("Planned: 15 cases, 720 fits maximum, 30 matrix calls maximum")
    print("Initialization performed no generation or model fits.")


if __name__ == "__main__":
    main()
