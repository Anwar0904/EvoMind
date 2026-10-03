import argparse
import json

import pandas as pd

from backend.agents.data_scientist import assess_classification_dataset
from backend.agents.data_scientist_reasoning import reason_about_dataset
from backend.ai.ollama import OllamaClient


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen2.5:3b")
    parser.add_argument("--timeout", type=float, default=120)
    args = parser.parse_args()

    X = pd.DataFrame({
        "age": [20, 25, 30, 35, 40, 45, 50, 55],
        "city": ["Lahore", "Peshawar"] * 4,
    })
    y = pd.Series([0, 1] * 4, name="target")

    assessment = assess_classification_dataset(
        X, y, validation_fraction=0.5, random_seed=42
    )
    original_status = assessment["status"]

    client = OllamaClient(
        model=args.model,
        timeout_seconds=args.timeout,
    )
    output = reason_about_dataset(
        client,
        assessment,
        objective=(
            'Give exactly two observations, at most one suggested action, and one limitation. Keep each explanation under 25 words. Describe the observed class balance accurately. Do not invent problems or override the assessment.'
        ),
        timeout_seconds=args.timeout,
    )

    assert assessment["status"] == original_status
    assert output["reasoning"]["assessment_status"] == original_status
    assert output["evidence"]["dataset"]["row_count"] == 8

    print("Model:", args.model)
    print("Deterministic assessment:", original_status)
    print(json.dumps(output["reasoning"], indent=2, ensure_ascii=False))
    print("PASS: real LLM reasoning passed structure and evidence-reference checks")
    print("Narrative accuracy still requires review; no suggested action was executed.")


if __name__ == "__main__":
    main()
