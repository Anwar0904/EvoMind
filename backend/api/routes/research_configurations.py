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
from backend.database.dependencies import (
    get_db,
)
from backend.models.user import User
from backend.schemas.research_configuration import (
    ResearchConfigurationBundleResponse,
    ResearchConfigurationCreateRequest,
    ResearchConfigurationCreateResponse,
)
from backend.services.projects import (
    get_project_for_owner,
)
from backend.services.research_configurations import (
    ResearchConfigurationConflictError,
    create_research_configuration,
    get_research_configuration_bundle,
)

router = APIRouter(
    prefix="/projects/{project_id}/research-configurations",
)


@router.post(
    "",
    response_model=ResearchConfigurationCreateResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_research_configuration_route(
    project_id: uuid.UUID,
    payload: ResearchConfigurationCreateRequest,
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
        (
            ml_configuration,
            pipeline_version,
            evaluation_protocol,
        ) = create_research_configuration(
            db,
            project_id=project_id,
            request=payload,
        )

    except LookupError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc

    except ResearchConfigurationConflictError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc

    except ValueError as exc:
        raise HTTPException(
            status_code=(status.HTTP_422_UNPROCESSABLE_ENTITY),
            detail=str(exc),
        ) from exc

    return ResearchConfigurationCreateResponse(
        ml_configuration=(ml_configuration),
        pipeline_version=(pipeline_version),
        evaluation_protocol=(evaluation_protocol),
    )


@router.get(
    "/{dataset_version_id}",
    response_model=(ResearchConfigurationBundleResponse),
)
def get_research_configuration_route(
    project_id: uuid.UUID,
    dataset_version_id: uuid.UUID,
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
        (
            ml_configuration,
            pipeline_versions,
            evaluation_protocols,
        ) = get_research_configuration_bundle(
            db,
            project_id=project_id,
            dataset_version_id=(dataset_version_id),
        )

    except LookupError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc

    return ResearchConfigurationBundleResponse(
        ml_configuration=(ml_configuration),
        pipeline_versions=(pipeline_versions),
        evaluation_protocols=(evaluation_protocols),
    )
