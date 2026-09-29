import json
from pathlib import Path

from sklearn.datasets import load_breast_cancer

from backend.ai.ollama import OllamaClient
from backend.ai.search import run_evolution_round


EXAMPLE_PATH = (
    Path(__file__).resolve().parents[1]
    / "contracts"
    / "examples"
    / "pipeline.v1.json"
)


def main():
    dataset = load_breast_cancer(as_frame=True)
    current = json.loads(EXAMPLE_PATH.read_text(encoding="utf-8"))
    client = OllamaClient(model="qwen2.5:3b", timeout_seconds=120)

    result = run_evolution_round(
        client,
        current,
        "Suggest a different logistic regression C value to improve macro F1.",
        dataset.data,
        dataset.target,
        numeric_columns=dataset.data.columns.tolist(),
        categorical_columns=[],
        validation_fraction=0.2,
        random_seed=42,
        timeout_seconds=60,
    )

    print("Current metrics:", result["comparison"]["baseline_metrics"])
    print("Candidate metrics:", result["comparison"]["candidate_metrics"])
    print("Macro F1 gain:", result["selection"]["f1_macro_gain"])
    print("Candidate accepted:", result["selection"]["accepted"])
    print("Selected pipeline:", json.dumps(result["selection"]["pipeline"]))


if __name__ == "__main__":
    main()
