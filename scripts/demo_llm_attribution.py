"""Inspect saved benchmark provenance without executing searches."""
import argparse
import json
from pathlib import Path
from uuid import uuid4

from backend.agents.comparison_execution import memory_record_hash
from backend.evolution.llm_attribution import build_llm_attribution


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", type=Path, required=True)
    args = parser.parse_args()
    benchmark = json.loads(args.benchmark.read_text(encoding="utf-8"))
    source_hash = memory_record_hash(benchmark)
    cases = []
    totals = {
        "proposal_attempts": 0,
        "admitted_proposals": 0,
        "admitted_completed": 0,
        "admitted_failed": 0,
        "admitted_without_recorded_evaluation": 0,
        "evaluations_outside_completed_history": 0,
    }

    for case in benchmark["cases"]:
        attribution = build_llm_attribution(case["strategies"]["llm_guided"])
        proposals = attribution["proposals"]
        admitted = [proposal for proposal in proposals if proposal["admitted"]]
        counts = {
            "proposal_attempts": len(proposals),
            "admitted_proposals": len(admitted),
            "admitted_completed": sum(
                proposal["evaluation_status"] == "completed" for proposal in admitted
            ),
            "admitted_failed": sum(
                proposal["evaluation_status"] == "failed" for proposal in admitted
            ),
            "admitted_without_recorded_evaluation": sum(
                proposal["evaluation_status"] == "not_recorded" for proposal in admitted
            ),
            "evaluations_outside_completed_history":
                attribution["evaluations_outside_completed_history"],
        }
        for key, value in counts.items():
            totals[key] += value
        cases.append({
            "dataset": case["dataset"],
            "joint_seed": case["joint_seed"],
            "counts": counts,
            "attribution": attribution,
        })
        winner = attribution["winner"]
        origin = winner["origin"]
        print(
            case["dataset"], "seed", case["joint_seed"],
            "| admitted:", counts["admitted_proposals"],
            "| completed:", counts["admitted_completed"],
            "| without recorded evaluation:",
            counts["admitted_without_recorded_evaluation"],
            "| winner origin:", origin["operator"] if origin else "unresolved",
            "| LLM ancestor roots:", len(winner["llm_ancestor_proposal_ids"]),
        )
        if case["dataset"] == "breast_cancer" and case["joint_seed"] == 17:
            for proposal in proposals:
                print(
                    "  Proposal:", proposal["proposal_status"],
                    "| evaluation:", proposal["evaluation_status"],
                    "| converged:", proposal["converged"],
                    "| metrics:", proposal["metrics"],
                    "| evaluated descendants:",
                    len(proposal["evaluated_descendant_ids"]),
                )

    report = {
        "schema_version": "1.0",
        "study": "saved_llm_proposal_attribution",
        "source_benchmark_sha256": source_hash,
        "source_benchmark_path": str(args.benchmark),
        "cases": cases,
        "totals": totals,
        "limitations": [
            "Recorded ancestry is not a causal effect estimate.",
            "The original benchmark and its measured scores remain unchanged.",
            "Missing recorded evaluations are not fabricated.",
            "This report performs no fitting or provider requests.",
        ],
    }
    destination = Path("artifacts/evaluations/llm_attribution")
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / f"{uuid4()}.json"
    with path.open("x", encoding="utf-8") as output:
        output.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if json.loads(path.read_text(encoding="utf-8")) != report:
        raise ValueError("Attribution JSON differs on readback.")
    current = json.loads(args.benchmark.read_text(encoding="utf-8"))
    if memory_record_hash(current) != source_hash:
        raise ValueError("Source benchmark changed during attribution.")
    print("Totals:", json.dumps(totals, sort_keys=True))
    print("Saved attribution:", path)
    print("PASS: attribution readback matched; source benchmark unchanged")


if __name__ == "__main__":
    main()
