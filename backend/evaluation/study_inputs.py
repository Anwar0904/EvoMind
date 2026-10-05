"""Input evidence for the frozen Ollama development study."""
from copy import deepcopy
import hashlib
import json
from urllib.request import Request, urlopen

from backend.ai.factory import create_llm_client
from backend.ai.llm_provenance import collect_provider_runtime_provenance


def evidence_hash(value):
    content = json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False,
    )
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _frame_evidence(X, y):
    content = {
        "columns": list(X.columns),
        "feature_dtypes": [str(dtype) for dtype in X.dtypes],
        "target_dtype": str(y.dtype),
        "indexes": X.index.tolist(),
        "features": X.to_numpy().tolist(),
        "targets": y.tolist(),
    }
    return {"rows": len(X), "sha256": evidence_hash(content)}


def collect_study_dataset(args, name):
    from pathlib import Path
    from sklearn.model_selection import train_test_split
    from backend.agents.data_scientist import assess_classification_dataset
    from backend.evaluation.splitting import split_classification_data
    from backend.evolution.search_space import (
        classification_search_space, describe_classification_search_space,
    )
    from scripts.benchmark_llm_search_ablation import LOADERS
    from scripts.benchmark_search_baselines import prepare_dataset

    if name not in LOADERS:
        raise ValueError("Unknown study dataset.")
    dataset = LOADERS[name](as_frame=True)
    source = _frame_evidence(dataset.data, dataset.target)
    X, y, preparation = prepare_dataset(
        dataset.data, dataset.target, args.duplicate_policy,
    )
    prepared = _frame_evidence(X, y)
    development_X, reserved_X, development_y, reserved_y = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y,
    )
    if not development_X.index.intersection(reserved_X.index).empty:
        raise ValueError("Study development and reserved rows overlap.")

    partitions = {}
    for seed in args.seeds:
        assessment = assess_classification_dataset(
            development_X, development_y,
            validation_fraction=0.2, random_seed=seed,
        )
        if assessment["status"] != "eligible_for_search":
            raise ValueError("Study dataset requires review.")
        split = split_classification_data(
            development_X, development_y,
            validation_fraction=0.2, random_seed=seed,
        )
        partitions[str(seed)] = {
            "train": _frame_evidence(split.X_train, split.y_train),
            "validation": _frame_evidence(split.X_validation, split.y_validation),
        }

    reference = json.loads(
        Path("contracts/examples/pipeline.v1.json").read_text(encoding="utf-8")
    )
    reference["model"]["hyperparameters"]["max_iter"] = 5000
    space = classification_search_space(reference, forest_random_state=42)
    return {
        "source": source,
        "prepared": prepared,
        "preparation": deepcopy(preparation),
        "development": _frame_evidence(development_X, development_y),
        "reserved": _frame_evidence(reserved_X, reserved_y),
        "partitions": partitions,
        "shared_search_space_sha256": evidence_hash(
            describe_classification_search_space(space)
        ),
    }


def collect_study_runtime(args):
    if args.provider != "ollama":
        raise ValueError("This development protocol requires Ollama.")
    client = create_llm_client(
        args.provider, args.model, timeout_seconds=args.timeout,
        max_output_tokens=args.max_output_tokens,
        generation_options=args.generation_options,
    )
    report = collect_provider_runtime_provenance(client)
    if report["model_identity"]["status"] != "available":
        raise ValueError("Installed model identity must be available.")

    def metadata(endpoint, payload=None):
        request = Request(
            client.base_url.rstrip("/") + endpoint,
            data=None if payload is None else json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="GET" if payload is None else "POST",
        )
        with urlopen(request, timeout=min(15, args.timeout)) as response:
            result = json.load(response)
        if not isinstance(result, dict):
            raise ValueError("Invalid runtime metadata.")
        return result

    version = metadata("/api/version").get("version")
    shown = metadata("/api/show", {"model": args.model})
    if not isinstance(version, str) or not version.strip():
        raise ValueError("Ollama version must be available.")
    template = shown.get("template")
    system = shown.get("system", "")
    if not isinstance(template, str) or not template or not isinstance(system, str):
        raise ValueError("Model template and system metadata are required.")

    return {
        "provider": "ollama",
        "model_identity": deepcopy(report["model_identity"]),
        "configuration": deepcopy(report["configuration"]),
        "environment": deepcopy(report["environment"]),
        "ollama_version": version,
        "template_sha256": hashlib.sha256(template.encode("utf-8")).hexdigest(),
        "system_sha256": hashlib.sha256(system.encode("utf-8")).hexdigest(),
    }
