import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.models.dataset import Dataset
from backend.models.dataset_version import (
    DatasetVersion,
)


def create_dataset_with_version(
    db: Session,
    *,
    project_id: uuid.UUID,
    dataset_id: uuid.UUID,
    version_id: uuid.UUID,
    dataset_name: str,
    original_filename: str,
    stored_path: str,
    sha256: str,
    size_bytes: int,
    row_count: int,
    column_count: int,
) -> tuple[Dataset, DatasetVersion]:
    dataset = Dataset(
        id=dataset_id,
        project_id=project_id,
        name=dataset_name,
    )

    version = DatasetVersion(
        id=version_id,
        dataset_id=dataset_id,
        version_number=1,
        original_filename=original_filename,
        stored_path=stored_path,
        sha256=sha256,
        size_bytes=size_bytes,
        row_count=row_count,
        column_count=column_count,
        status="ready",
    )

    db.add(dataset)
    db.add(version)

    db.commit()

    db.refresh(dataset)
    db.refresh(version)

    return dataset, version


def list_datasets_for_project(
    db: Session,
    *,
    project_id: uuid.UUID,
) -> list[
    tuple[Dataset, DatasetVersion | None]
]:
    datasets = list(
        db.scalars(
            select(Dataset)
            .where(
                Dataset.project_id
                == project_id
            )
            .order_by(
                Dataset.created_at.desc()
            )
        ).all()
    )

    result = []

    for dataset in datasets:
        latest_version = db.scalar(
            select(DatasetVersion)
            .where(
                DatasetVersion.dataset_id
                == dataset.id
            )
            .order_by(
                DatasetVersion.version_number.desc()
            )
            .limit(1)
        )

        result.append(
            (
                dataset,
                latest_version,
            )
        )

    return result


def get_dataset_for_project(
    db: Session,
    *,
    dataset_id: uuid.UUID,
    project_id: uuid.UUID,
) -> tuple[
    Dataset,
    DatasetVersion | None,
] | None:
    dataset = db.scalar(
        select(Dataset).where(
            Dataset.id == dataset_id,
            Dataset.project_id
            == project_id,
        )
    )

    if dataset is None:
        return None

    latest_version = db.scalar(
        select(DatasetVersion)
        .where(
            DatasetVersion.dataset_id
            == dataset.id
        )
        .order_by(
            DatasetVersion.version_number.desc()
        )
        .limit(1)
    )

    return (
        dataset,
        latest_version,
    )