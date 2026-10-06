from sqlalchemy.orm import Session

from backend.integrations.evolution_search import (
    run_persisted_evolution_search,
)
from backend.models.evolution_job import (
    EvolutionJob,
)


def execute_research_evolution_job(
    db: Session,
    job: EvolutionJob,
) -> None:
    if job.job_type != "run_evolution":
        raise ValueError(
            "Unsupported evolution job type."
        )

    run_persisted_evolution_search(
        db,
        evolution_run_id=(
            job.evolution_run_id
        ),
    )
