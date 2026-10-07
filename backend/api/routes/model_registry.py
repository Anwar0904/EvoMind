import uuid

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from backend.api.dependencies import get_current_user
from backend.database.dependencies import get_db
from backend.models.user import User
from backend.schemas.model_registry import RegisterModelRequest, RegisteredModelResponse
from backend.services.model_registry import (
    ModelRegistrationInvalid,
    ModelRegistrationUnavailable,
    get_registered_model_for_project,
    list_registered_models_for_project,
    register_verified_model,
    retire_registered_model,
)
from backend.services.projects import get_project_for_owner


router = APIRouter(prefix="/projects/{project_id}/model-registry", tags=["Model Registry"])


def _require_project(db: Session, *, project_id: uuid.UUID, owner_id: uuid.UUID):
    project = get_project_for_owner(db, project_id=project_id, owner_id=owner_id)
    if project is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Project not found.")
    return project


@router.post("/register", response_model=RegisteredModelResponse, status_code=status.HTTP_201_CREATED)
def register_model_route(
    project_id: uuid.UUID,
    request: RegisterModelRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    _require_project(db, project_id=project_id, owner_id=current_user.id)
    try:
        return register_verified_model(db, project_id=project_id, evolution_run_id=request.evolution_run_id)
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ModelRegistrationUnavailable as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except ModelRegistrationInvalid as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Persisted model evidence failed research-contract verification.") from exc


@router.get("", response_model=list[RegisteredModelResponse])
def list_registered_models_route(
    project_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    _require_project(db, project_id=project_id, owner_id=current_user.id)
    return list_registered_models_for_project(db, project_id=project_id)


@router.get("/{registered_model_id}", response_model=RegisteredModelResponse)
def get_registered_model_route(
    project_id: uuid.UUID,
    registered_model_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    _require_project(db, project_id=project_id, owner_id=current_user.id)
    model = get_registered_model_for_project(db, project_id=project_id, registered_model_id=registered_model_id)
    if model is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Registered model not found.")
    return model


@router.post("/{registered_model_id}/retire", response_model=RegisteredModelResponse)
def retire_registered_model_route(
    project_id: uuid.UUID,
    registered_model_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    _require_project(db, project_id=project_id, owner_id=current_user.id)
    try:
        return retire_registered_model(db, project_id=project_id, registered_model_id=registered_model_id)
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
