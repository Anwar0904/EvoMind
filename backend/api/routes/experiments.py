import uuid

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    status,
)
from sqlalchemy.orm import Session

from backend.api.dependencies import get_current_user
from backend.database.dependencies import get_db
from backend.models.user import User
from backend.schemas.experiment import (
    ExperimentCreateRequest,
    ExperimentResponse,
    ExperimentResultEnvelopeResponse,
)
from backend.services.experiments import (
    create_experiment,
    get_experiment_for_project,
    get_experiment_result_envelope,
    list_experiments_for_project,
)
from backend.services.projects import get_project_for_owner

router = APIRouter(
    prefix="/projects/{project_id}/experiments",
)


@router.post(
    "",
    response_model=ExperimentResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_experiment_route(
    project_id: uuid.UUID,
    payload: ExperimentCreateRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    project = get_project_for_owner(
        db,
        project_id=project_id,
        owner_id=current_user.id,
    )

    if project is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Project not found",
        )

    try:
        return create_experiment(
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
    response_model=list[ExperimentResponse],
)
def list_experiments_route(
    project_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    project = get_project_for_owner(
        db,
        project_id=project_id,
        owner_id=current_user.id,
    )

    if project is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Project not found",
        )

    return list_experiments_for_project(
        db,
        project_id=project_id,
    )


@router.get(
    "/{experiment_id}",
    response_model=ExperimentResponse,
)
def get_experiment_route(
    project_id: uuid.UUID,
    experiment_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    project = get_project_for_owner(
        db,
        project_id=project_id,
        owner_id=current_user.id,
    )

    if project is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Project not found",
        )

    experiment = get_experiment_for_project(
        db,
        experiment_id=experiment_id,
        project_id=project_id,
    )

    if experiment is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Experiment not found",
        )

    return experiment


@router.get(
    "/{experiment_id}/result",
    response_model=(ExperimentResultEnvelopeResponse),
)
def get_experiment_result_route(
    project_id: uuid.UUID,
    experiment_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    project = get_project_for_owner(
        db,
        project_id=project_id,
        owner_id=current_user.id,
    )

    if project is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Project not found",
        )

    experiment = get_experiment_for_project(
        db,
        experiment_id=experiment_id,
        project_id=project_id,
    )

    if experiment is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Experiment not found",
        )

    try:
        return get_experiment_result_envelope(
            db,
            experiment=experiment,
        )

    except RuntimeError as exc:
        raise HTTPException(
            status_code=(status.HTTP_500_INTERNAL_SERVER_ERROR),
            detail="Stored research evidence failed contract verification.",
        ) from exc
