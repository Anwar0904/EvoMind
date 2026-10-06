import uuid

from sqlalchemy.orm import Session

from backend.core.config import settings
from backend.evolution.lineage import pipeline_id
from backend.evolution.records import (
    load_search_record,
)
from backend.evolution.storage import (
    LocalSearchStore,
)
from backend.services.evolution_runs import (
    get_evolution_run_for_project,
)


def _generation_summary(
    generation: dict,
) -> dict:
    ranked = generation["population"]["ranked"]
    failures = generation["population"]["failures"]
    survivors = generation["survivors"]

    best_f1 = None

    if ranked:
        best_f1 = ranked[0]["metrics"]["f1_macro"]

    return {
        "generation": generation["generation"],
        "candidate_count": len(
            generation["candidate_pipelines"]
        ),
        "successful_count": len(ranked),
        "failed_count": len(failures),
        "survivor_count": len(survivors),
        "new_evaluations": (
            generation["new_evaluations"]
        ),
        "total_evaluations": (
            generation["total_evaluations"]
        ),
        "best_f1_macro": best_f1,
    }


def get_evolution_result(
    db: Session,
    *,
    evolution_run_id: uuid.UUID,
    project_id: uuid.UUID,
) -> dict:
    run = get_evolution_run_for_project(
        db,
        evolution_run_id=evolution_run_id,
        project_id=project_id,
    )

    if run is None:
        raise LookupError(
            "Evolution run not found."
        )

    store = LocalSearchStore(
        settings.evolution_search_storage_path
    )

    try:
        record = load_search_record(
            str(run.search_id),
            store,
        )
    except FileNotFoundError:
        return {
            "search_id": run.search_id,
            "status": run.status,
            "result_available": False,
            "stop_reason": run.stop_reason,
            "duration_seconds": None,
            "total_evaluations": (
                run.total_evaluations
            ),
            "best_candidate": None,
            "generations": [],
            "error": run.last_error,
        }

    except ValueError as exc:
        raise RuntimeError("Stored evolution result violates the research contract.") from exc

    if (
        record["dataset_version_id"]
        != str(run.dataset_version_id)
        or record["evaluation_protocol_id"]
        != str(run.evaluation_protocol_id)
    ):
        raise RuntimeError(
            "Stored evolution result identity "
            "does not match the run."
        )

    result = record["result"]

    best = result["survivors"][0]

    return {
        "search_id": run.search_id,
        "status": run.status,
        "result_available": True,
        "stop_reason": result["stop_reason"],
        "duration_seconds": (
            result["duration_seconds"]
        ),
        "total_evaluations": (
            result["total_evaluations"]
        ),
        "best_candidate": {
            "pipeline_id": pipeline_id(
                result["best_pipeline"]
            ),
            "pipeline": result[
                "best_pipeline"
            ],
            "metrics": best["metrics"],
            "converged": best["converged"],
        },
        "generations": [
            _generation_summary(generation)
            for generation
            in result["history"]
        ],
        "error": run.last_error,
    }
