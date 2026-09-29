import json
from pathlib import Path

from sklearn.datasets import load_breast_cancer

from backend.ai.ollama import OllamaClient
from backend.ai.search import run_evolution_search


EXAMPLE_PATH = (
    Path(__file__).resolve().parents[1]
    / "contracts"
    / "examples"
    / "pipeline.v1.json"
)


def main():
    dataset = load_breast_cancer(as_frame=True)
    initial = json.loads(EXAMPLE_PATH.read_text(encoding="utf-8"))

    result = run_evolution_search(
        OllamaClient(model="qwen2.5:3b", timeout_seconds=120),
        initial,
        "Improve validation macro F1 by proposing a different C value.",
        dataset.data,
        dataset.target,
        numeric_columns=dataset.data.columns.tolist(),
        categorical_columns=[],
        validation_fraction=0.2,
        random_seed=42,
        timeout_seconds=60,
        max_rounds=2,
    )

    for entry in result["history"]:
        proposed_c = entry["candidate"]["model"]["hyperparameters"]["C"]
        if entry["status"] == "skipped_duplicate":
            print(
                f"Round {entry['round']}: proposed C={proposed_c}, "
                "skipped because this pipeline was already tried"
            )
            continue

        comparison = entry["comparison"]
        print(
            f"Round {entry['round']}: proposed C={proposed_c}, "
            f"current F1={comparison['baseline_metrics']['f1_macro']:.4f}, "
            f"candidate F1={comparison['candidate_metrics']['f1_macro']:.4f}, "
            f"accepted={entry['selection']['accepted']}"
        )

    best_c = result["best_pipeline"]["model"]["hyperparameters"]["C"]
    print(f"Final selected C={best_c}")


if __name__ == "__main__":
    main()
