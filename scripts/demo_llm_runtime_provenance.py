"""Save model metadata without generating text."""
import argparse
import json
from pathlib import Path
from uuid import uuid4

from backend.ai.ollama import OllamaClient
from backend.ai.llm_provenance import collect_llm_runtime_provenance


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen2.5:3b")
    parser.add_argument("--metadata-timeout", type=float, default=5)
    parser.add_argument("--generation-options", type=json.loads, default=None)
    args = parser.parse_args()
    client = OllamaClient(
        model=args.model,
        timeout_seconds=30,
        generation_options=args.generation_options,
    )
    report = collect_llm_runtime_provenance(
        client, metadata_timeout_seconds=args.metadata_timeout,
    )
    destination = Path("artifacts/evaluations/llm_runtime")
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / f"{uuid4()}.json"
    with path.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if json.loads(path.read_text(encoding="utf-8")) != report:
        raise RuntimeError("Runtime snapshot readback differs.")
    print("Model requested:", report["configuration"]["model_requested"])
    print("Identity status:", report["model_identity"]["status"])
    print("Installed model:", report["model_identity"]["model_name"])
    print("Model digest:", report["model_identity"]["digest"])
    print("Code commit:", report["code"]["code_commit"])
    print("Working tree dirty:", report["code"]["working_tree_dirty"])
    print("Saved snapshot:", path.resolve())
    print("PASS: finite JSON snapshot saved and readback matched")
    print("No generation request or model fit was performed.")


if __name__ == "__main__":
    main()
