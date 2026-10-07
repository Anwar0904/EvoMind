import uuid

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    status,
)
from sqlalchemy.orm import Session

from backend.api.dependencies import (
    get_current_user,
)
from backend.database.dependencies import get_db
from backend.models.user import User
from backend.schemas.agent_observability import SearchAgentObservabilityResponse
from backend.schemas.evolution import (
    EvolutionProgressResponse,
    EvolutionResultResponse,
    EvolutionRunCreate,
    EvolutionRunResponse,
)
from backend.services.agent_observability import (
    AgentObservabilityError,
    get_search_agent_observability,
)
from backend.services.evolution_results import (
    get_evolution_result,
)
from backend.services.evolution_runs import (
    create_evolution_run,
    get_evolution_progress,
    get_evolution_run_for_project,
    list_evolution_runs_for_project,
)
from backend.services.projects import (
    get_project_for_owner,
)


router = APIRouter(
    prefix="/projects/{project_id}/evolution-runs",
)


def _require_project(
    db: Session,
    *,
    project_id: uuid.UUID,
    owner_id: uuid.UUID,
):
    project = get_project_for_owner(
        db,
        project_id=project_id,
        owner_id=owner_id,
    )

    if project is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Project not found",
        )

    return project


@router.post(
    "",
    response_model=EvolutionRunResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_evolution_run_route(
    project_id: uuid.UUID,
    payload: EvolutionRunCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(
        get_current_user
    ),
):
    _require_project(
        db,
        project_id=project_id,
        owner_id=current_user.id,
    )

    try:
        return create_evolution_run(
            db,
            project_id=project_id,
            request=payload,
        )

    except LookupError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc

    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc


@router.get(
    "",
    response_model=list[EvolutionRunResponse],
)
def list_evolution_runs_route(
    project_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(
        get_current_user
    ),
):
    _require_project(
        db,
        project_id=project_id,
        owner_id=current_user.id,
    )

    return list_evolution_runs_for_project(
        db,
        project_id=project_id,
    )


@router.get(
    "/{evolution_run_id}",
    response_model=EvolutionRunResponse,
)
def get_evolution_run_route(
    project_id: uuid.UUID,
    evolution_run_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(
        get_current_user
    ),
):
    _require_project(
        db,
        project_id=project_id,
        owner_id=current_user.id,
    )

    run = get_evolution_run_for_project(
        db,
        evolution_run_id=evolution_run_id,
        project_id=project_id,
    )

    if run is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Evolution run not found",
        )

    return run


@router.get(
    "/{evolution_run_id}/progress",
    response_model=EvolutionProgressResponse,
)
def get_evolution_progress_route(
    project_id: uuid.UUID,
    evolution_run_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(
        get_current_user
    ),
):
    _require_project(
        db,
        project_id=project_id,
        owner_id=current_user.id,
    )

    try:
        return get_evolution_progress(
            db,
            evolution_run_id=evolution_run_id,
            project_id=project_id,
        )

    except LookupError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc

    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Stored research evidence failed contract verification.",
        ) from exc



@router.get(
    "/{evolution_run_id}/result",
    response_model=EvolutionResultResponse,
)
def get_evolution_result_route(
    project_id: uuid.UUID,
    evolution_run_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(
        get_current_user
    ),
):
    _require_project(
        db,
        project_id=project_id,
        owner_id=current_user.id,
    )

    try:
        return get_evolution_result(
            db,
            evolution_run_id=evolution_run_id,
            project_id=project_id,
        )

    except LookupError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc

    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Stored research evidence failed contract verification.",
        ) from exc


@router.get(
    "/{evolution_run_id}/agent-observability",
    response_model=SearchAgentObservabilityResponse,
)
def get_agent_observability_route(
    project_id: uuid.UUID,
    evolution_run_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    _require_project(db, project_id=project_id, owner_id=current_user.id)

    try:
        return get_search_agent_observability(
            db, project_id=project_id, evolution_run_id=evolution_run_id,
        )
    except LookupError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=str(exc),
        ) from exc
    except AgentObservabilityError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Stored research evidence failed contract verification.",
        ) from exc
    except ValueError as exc:
        # A corrupt persisted record is an internal integrity error, not bad input.
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Stored search observability evidence is invalid.",
        ) from exc
