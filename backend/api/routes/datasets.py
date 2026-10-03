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
from sqlalchemy.orm import Session

from backend.api.dependencies import (
    get_current_user,
)
from backend.database.dependencies import get_db
from backend.models.user import User
from backend.schemas.dataset import (
    DatasetResponse,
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
    create_dataset_with_version,
    get_dataset_for_project,
    list_datasets_for_project,
)
from backend.services.projects import (
    get_project_for_owner,
)


router = APIRouter()


def build_dataset_response(
    dataset,
    version,
) -> DatasetResponse:
    return DatasetResponse(
        id=dataset.id,
        project_id=dataset.project_id,
        name=dataset.name,
        created_at=dataset.created_at,
        latest_version=version,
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
    current_user: User = Depends(
        get_current_user
    ),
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

        metadata = validate_csv_file(
            stored.path
        )

        dataset, version = (
            create_dataset_with_version(
                db,
                project_id=project_id,
                dataset_id=dataset_id,
                version_id=version_id,
                dataset_name=name.strip(),
                original_filename=(
                    stored.original_filename
                ),
                stored_path=str(
                    stored.path
                ),
                sha256=stored.sha256,
                size_bytes=stored.size_bytes,
                row_count=metadata.row_count,
                column_count=(
                    metadata.column_count
                ),
            )
        )

        return build_dataset_response(
            dataset,
            version,
        )

    except (
        DatasetStorageError,
        DatasetValidationError,
    ) as exc:
        if stored_path is not None:
            stored_path.unlink(
                missing_ok=True
            )

        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc

    except Exception:
        db.rollback()

        if stored_path is not None:
            stored_path.unlink(
                missing_ok=True
            )

        raise


@router.get(
    "/projects/{project_id}/datasets",
    response_model=list[DatasetResponse],
)
def list_datasets(
    project_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(
        get_current_user
    ),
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
        )
        for dataset, version in records
    ]


@router.get(
    "/projects/{project_id}/datasets/{dataset_id}",
    response_model=DatasetResponse,
)
def get_dataset(
    project_id: uuid.UUID,
    dataset_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(
        get_current_user
    ),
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

    result = get_dataset_for_project(
        db,
        dataset_id=dataset_id,
        project_id=project_id,
    )

    if result is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Dataset not found",
        )

    dataset, version = result

    return build_dataset_response(
        dataset,
        version,
    )