import argparse
import json
from copy import deepcopy

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from backend.agents.data_scientist import assess_classification_dataset
from backend.agents.research import (
    propose_research_hypotheses,
    validate_research_hypotheses,
)
from backend.ai.ollama import OllamaClient


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen2.5:3b")
    parser.add_argument("--timeout", type=float, default=300)
    args = parser.parse_args()

    dataset = load_breast_cancer(as_frame=True)
    X_development, X_test, y_development, y_test = train_test_split(
        dataset.data,
        dataset.target,
        test_size=0.2,
        random_state=42,
        stratify=dataset.target,
    )
    assert set(X_development.index).isdisjoint(X_test.index)

    assessment = assess_classification_dataset(
        X_development,
        y_development,
        validation_fraction=0.2,
        random_seed=42,
    )
    original = deepcopy(assessment)

    client = OllamaClient(
        model=args.model,
        timeout_seconds=args.timeout,
    )
    output = propose_research_hypotheses(
        client,
        assessment,
        objective=(
            "Improve validation macro F1. Propose exactly one hypothesis "
            "with concise explanations and one evaluation limitation."
        ),
        timeout_seconds=args.timeout,
    )

    validate_research_hypotheses(output["research"], assessment)
    assert assessment == original
    assert output["assessment_status"] == assessment["status"]
    assert output["evidence"]["dataset"]["row_count"] == len(X_development)
    assert output["hypothesis_review_required"] is True

    print("Model requested:", args.model)
    print("Development rows:", len(X_development))
    print("Reserved test rows:", len(y_test))
    print("Assessment status:", assessment["status"])
    print(json.dumps(output["research"], indent=2, ensure_ascii=False))
    print("PASS: real research hypotheses passed structure and reference checks")
    print("Hypothesis validity requires experiments; no comparison was executed.")
    print("Free-text rationale and limitations still require factual review.")


if __name__ == "__main__":
    main()
