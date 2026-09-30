import json
from pathlib import Path

from sklearn.datasets import load_breast_cancer

from backend.ai.ollama import OllamaClient
from backend.evolution.search import run_population_search


EXAMPLE_PATH = (
    Path(__file__).resolve().parents[1]
    / "contracts"
    / "examples"
    / "pipeline.v1.json"
)


def main():
    dataset = load_breast_cancer(as_frame=True)
    parent = json.loads(EXAMPLE_PATH.read_text(encoding="utf-8"))

    result = run_population_search(
        [parent],
        dataset.data,
        dataset.target,
        offspring_per_parent=4,
        survivor_count=2,
        max_generations=1,
        numeric_columns=dataset.data.columns.tolist(),
        categorical_columns=[],
        validation_fraction=0.2,
        random_seed=42,
        timeout_seconds=60,
        llm_client=OllamaClient(model="qwen2.5:3b", timeout_seconds=120),
        objective="Improve macro F1 by proposing a different valid pipeline.",
    )

    for generation in result["history"]:
        print(
            f"Generation {generation['generation']}: "
            f"{generation['new_evaluations']} new evaluations"
        )
        for attempt in generation["llm_attempts"]:
            print(f"  LLM attempt: {attempt['status']}")
            if "pipeline" in attempt:
                print(
                    "    Proposed pipeline:",
                    json.dumps(attempt["pipeline"], sort_keys=True),
                )
            else:
                print(f"    Error: {attempt['message']}")

        for survivor in generation["survivors"]:
            pipeline = survivor["pipeline"]
            parameters = pipeline["model"]["hyperparameters"]
            scaler = pipeline["preprocessing"]["numeric"]["scaler"]
            print(
                f"  Survivor: C={parameters['C']}, scaler={scaler}, "
                f"class_weight={parameters['class_weight']}, "
                f"macro F1={survivor['metrics']['f1_macro']:.4f}"
            )
        print("  Failed:", len(generation["population"]["failures"]))

    print("Best pipeline:", json.dumps(result["best_pipeline"]))


if __name__ == "__main__":
    main()
