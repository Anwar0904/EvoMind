import argparse
import json
from pathlib import Path

from backend.agents.critic import (
    critique_comparison_record,
    validate_comparison_critique,
)
from backend.memory.comparison_records import load_comparison_record
from backend.memory.storage import LocalMemoryStore


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--record-id", required=True)
    parser.add_argument("--minimum-delta", type=float, default=0.01)
    args = parser.parse_args()

    store = LocalMemoryStore(ROOT / "artifacts" / "memory" / "comparisons")
    record = load_comparison_record(args.record_id, store)
    review = critique_comparison_record(
        record, minimum_absolute_delta=args.minimum_delta
    )
    validate_comparison_critique(review, record)

    print("Source comparison:", record["record_id"])
    print("Minimum absolute delta:", review["minimum_absolute_delta"])
    for item in review["reviews"]:
        print("\nComparison:", item["comparison"])
        print("Outcome:", item["outcome"])
        print("Measured macro F1 delta:", item["f1_macro_delta"])
        print("Reason:", item["reason"])

    print("\nPromotion allowed:", review["promotion_allowed"])
    print("Generalization:", review["generalization_assessment"])
    print("Leakage assessment:", review["leakage_assessment"])
    print("Limitations:", json.dumps(review["limitations"], indent=2))
    print("PASS: Critic review matches the persisted comparison evidence")
    print("No model fitting, LLM request, or model promotion was performed.")


if __name__ == "__main__":
    main()
