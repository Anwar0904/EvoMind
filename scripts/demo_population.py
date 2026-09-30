import json
from pathlib import Path

from sklearn.datasets import load_breast_cancer

from backend.evolution.mutation import generate_offspring
from backend.evolution.population import evaluate_population
from backend.evolution.selection import select_survivors


EXAMPLE_PATH = (
    Path(__file__).resolve().parents[1]
    / "contracts"
    / "examples"
    / "pipeline.v1.json"
)


def main():
    dataset = load_breast_cancer(as_frame=True)
    parent = json.loads(EXAMPLE_PATH.read_text(encoding="utf-8"))
    offspring = generate_offspring(parent, count=4, random_seed=42)

    result = evaluate_population(
        [parent, *offspring],
        dataset.data,
        dataset.target,
        numeric_columns=dataset.data.columns.tolist(),
        categorical_columns=[],
        validation_fraction=0.2,
        random_seed=42,
        timeout_seconds=60,
    )

    for position, entry in enumerate(result["ranked"], start=1):
        pipeline = entry["pipeline"]
        parameters = pipeline["model"]["hyperparameters"]
        scaler = pipeline["preprocessing"]["numeric"]["scaler"]
        print(
            f"Rank {position}: C={parameters['C']}, "
            f"scaler={scaler}, class_weight={parameters['class_weight']}, "
            f"macro F1={entry['metrics']['f1_macro']:.4f}"
        )
        for warning in entry["warnings"]:
            summary = warning["message"].splitlines()[0]
            print(f"  {warning['category']}: {summary}")

    survivors = select_survivors(result, count=2)
    print("Selected survivors:")
    for entry in survivors:
        parameters = entry["pipeline"]["model"]["hyperparameters"]
        print(
            f"  C={parameters['C']}, "
            f"macro F1={entry['metrics']['f1_macro']:.4f}"
        )

    print("Failed evaluations:", len(result["failures"]))
    for failure in result["failures"]:
        print("Failure:", failure["error"])


if __name__ == "__main__":
    main()
