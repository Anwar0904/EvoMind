import uuid
from pathlib import Path
from typing import Annotated

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    UploadFile,
    status,
)
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.api.dependencies import get_current_user
from backend.database.dependencies import get_db
from backend.models.user import User
from backend.schemas.dataset import (
    DatasetDetailResponse,
    DatasetResponse,
    DatasetVersionResponse,
)
from backend.services.dataset_storage import (
    DatasetStorageError,
    store_csv_upload,
)
from backend.services.dataset_validation import (
    DatasetValidationError,
    validate_csv_file,
)
from backend.services.datasets import (
    count_dataset_versions,
    create_dataset_version,
    create_dataset_with_version,
    dataset_version_hash_exists,
    get_dataset_for_project,
    get_dataset_version_by_number,
    get_latest_dataset_version,
    get_next_version_number,
    list_dataset_versions,
    list_datasets_for_project,
)
from backend.integrations.research_engine import (
    ResearchEngineIntegrationError,
    profile_csv_dataset,
)
from backend.services.projects import (
    get_project_for_owner,
)
from backend.schemas.dataset import DatasetAnalysisResponse

router = APIRouter()


def build_dataset_response(
    dataset,
    version,
    version_count: int,
) -> DatasetResponse:
    return DatasetResponse(
        id=dataset.id,
        project_id=dataset.project_id,
        name=dataset.name,
        created_at=dataset.created_at,
        latest_version=version,
        version_count=version_count,
    )


@router.post(
    "/projects/{project_id}/datasets",
    response_model=DatasetResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_dataset(
    project_id: uuid.UUID,
    name: Annotated[
        str,
        Form(min_length=1, max_length=255),
    ],
    file: Annotated[
        UploadFile,
        File(),
    ],
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> DatasetResponse:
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

    dataset_id = uuid.uuid4()
    version_id = uuid.uuid4()

    stored_path: Path | None = None

    try:
        stored = await store_csv_upload(
            file=file,
            project_id=project_id,
            dataset_id=dataset_id,
            version_id=version_id,
        )

        stored_path = stored.path

        metadata = validate_csv_file(stored.path)

        dataset, version = create_dataset_with_version(
            db,
            project_id=project_id,
            dataset_id=dataset_id,
            version_id=version_id,
            dataset_name=name.strip(),
            original_filename=(stored.original_filename),
            stored_path=str(stored.path),
            sha256=stored.sha256,
            size_bytes=stored.size_bytes,
            row_count=metadata.row_count,
            column_count=(metadata.column_count),
        )

        return build_dataset_response(
            dataset,
            version,
            version_count=1,
        )

    except (
        DatasetStorageError,
        DatasetValidationError,
    ) as exc:
        if stored_path is not None:
            stored_path.unlink(missing_ok=True)

        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc

    except Exception:
        db.rollback()

        if stored_path is not None:
            stored_path.unlink(missing_ok=True)

        raise


@router.get(
    "/projects/{project_id}/datasets",
    response_model=list[DatasetResponse],
)
def list_datasets(
    project_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> list[DatasetResponse]:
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

    records = list_datasets_for_project(
        db,
        project_id=project_id,
    )

    return [
        build_dataset_response(
            dataset,
            version,
            version_count,
        )
        for (
            dataset,
            version,
            version_count,
        ) in records
    ]


@router.get(
    "/projects/{project_id}/datasets/{dataset_id}",
    response_model=DatasetDetailResponse,
)
def get_dataset(
    project_id: uuid.UUID,
    dataset_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> DatasetDetailResponse:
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

    dataset = get_dataset_for_project(
        db,
        dataset_id=dataset_id,
        project_id=project_id,
    )

    if dataset is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Dataset not found",
        )

    versions = list_dataset_versions(
        db,
        dataset_id=dataset_id,
    )

    latest_version = versions[0] if versions else None

    return DatasetDetailResponse(
        id=dataset.id,
        project_id=dataset.project_id,
        name=dataset.name,
        created_at=dataset.created_at,
        latest_version=latest_version,
        version_count=len(versions),
        versions=versions,
    )


@router.get(
    "/projects/{project_id}/datasets/{dataset_id}/versions",
    response_model=list[DatasetVersionResponse],
)
def get_dataset_versions(
    project_id: uuid.UUID,
    dataset_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> list[DatasetVersionResponse]:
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

    dataset = get_dataset_for_project(
        db,
        dataset_id=dataset_id,
        project_id=project_id,
    )

    if dataset is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Dataset not found",
        )

    return list_dataset_versions(
        db,
        dataset_id=dataset_id,
    )


@router.get(
    "/projects/{project_id}/datasets/{dataset_id}/versions/{version_number}",
    response_model=DatasetVersionResponse,
)
def get_dataset_version(
    project_id: uuid.UUID,
    dataset_id: uuid.UUID,
    version_number: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> DatasetVersionResponse:
    if version_number < 1:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Version number must be at least 1",
        )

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

    dataset = get_dataset_for_project(
        db,
        dataset_id=dataset_id,
        project_id=project_id,
    )

    if dataset is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Dataset not found",
        )

    version = get_dataset_version_by_number(
        db,
        dataset_id=dataset_id,
        version_number=version_number,
    )

    if version is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Dataset version not found",
        )

    return version


@router.post(
    "/projects/{project_id}/datasets/{dataset_id}/versions",
    response_model=DatasetVersionResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_dataset_version(
    project_id: uuid.UUID,
    dataset_id: uuid.UUID,
    file: Annotated[
        UploadFile,
        File(),
    ],
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> DatasetVersionResponse:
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

    dataset = get_dataset_for_project(
        db,
        dataset_id=dataset_id,
        project_id=project_id,
    )

    if dataset is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Dataset not found",
        )

    version_id = uuid.uuid4()

    stored_path: Path | None = None

    try:
        stored = await store_csv_upload(
            file=file,
            project_id=project_id,
            dataset_id=dataset_id,
            version_id=version_id,
        )

        stored_path = stored.path

        metadata = validate_csv_file(stored.path)

        if dataset_version_hash_exists(
            db,
            dataset_id=dataset_id,
            sha256=stored.sha256,
        ):
            stored.path.unlink(missing_ok=True)

            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    "This dataset content already exists " "as a previous version."
                ),
            )

        version_number = get_next_version_number(
            db,
            dataset_id=dataset_id,
        )

        try:
            version = create_dataset_version(
                db,
                dataset_id=dataset_id,
                version_id=version_id,
                version_number=version_number,
                original_filename=(stored.original_filename),
                stored_path=str(stored.path),
                sha256=stored.sha256,
                size_bytes=stored.size_bytes,
                row_count=metadata.row_count,
                column_count=(metadata.column_count),
            )

        except IntegrityError as exc:
            db.rollback()

            stored.path.unlink(missing_ok=True)

            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    "A conflicting dataset version " "was created. Retry the upload."
                ),
            ) from exc

        return version

    except HTTPException:
        raise

    except (
        DatasetStorageError,
        DatasetValidationError,
    ) as exc:
        if stored_path is not None:
            stored_path.unlink(missing_ok=True)

        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc

    except Exception:
        db.rollback()

        if stored_path is not None:
            stored_path.unlink(missing_ok=True)

        raise


@router.post(
    "/projects/{project_id}/datasets/{dataset_id}/versions/{version_number}/analyze",
    response_model=DatasetAnalysisResponse,
)
def analyze_dataset_version(
    project_id: uuid.UUID,
    dataset_id: uuid.UUID,
    version_number: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> DatasetAnalysisResponse:
    if version_number < 1:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Version number must be at least 1",
        )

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

    dataset = get_dataset_for_project(
        db,
        dataset_id=dataset_id,
        project_id=project_id,
    )

    if dataset is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Dataset not found",
        )

    version = get_dataset_version_by_number(
        db,
        dataset_id=dataset_id,
        version_number=version_number,
    )

    if version is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Dataset version not found",
        )

    try:
        result = profile_csv_dataset(version.stored_path)
    except ResearchEngineIntegrationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc

    return DatasetAnalysisResponse.model_validate(result)
