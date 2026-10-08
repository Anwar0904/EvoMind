import uuid

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.models.dataset import Dataset
from backend.models.dataset_version import DatasetVersion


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


def get_dataset_for_project(
    db: Session,
    *,
    dataset_id: uuid.UUID,
    project_id: uuid.UUID,
) -> Dataset | None:
    statement = select(Dataset).where(
        Dataset.id == dataset_id,
        Dataset.project_id == project_id,
    )

    return db.scalar(statement)


def get_latest_dataset_version(
    db: Session,
    *,
    dataset_id: uuid.UUID,
) -> DatasetVersion | None:
    statement = (
        select(DatasetVersion)
        .where(DatasetVersion.dataset_id == dataset_id)
        .order_by(DatasetVersion.version_number.desc())
        .limit(1)
    )

    return db.scalar(statement)


def list_dataset_versions(
    db: Session,
    *,
    dataset_id: uuid.UUID,
) -> list[DatasetVersion]:
    statement = (
        select(DatasetVersion)
        .where(DatasetVersion.dataset_id == dataset_id)
        .order_by(DatasetVersion.version_number.desc())
    )

    return list(db.scalars(statement).all())


def count_dataset_versions(
    db: Session,
    *,
    dataset_id: uuid.UUID,
) -> int:
    statement = (
        select(func.count())
        .select_from(DatasetVersion)
        .where(DatasetVersion.dataset_id == dataset_id)
    )

    return int(db.scalar(statement) or 0)


def get_dataset_version_by_number(
    db: Session,
    *,
    dataset_id: uuid.UUID,
    version_number: int,
) -> DatasetVersion | None:
    statement = select(DatasetVersion).where(
        DatasetVersion.dataset_id == dataset_id,
        DatasetVersion.version_number == version_number,
    )

    return db.scalar(statement)


def dataset_version_hash_exists(
    db: Session,
    *,
    dataset_id: uuid.UUID,
    sha256: str,
) -> bool:
    statement = select(DatasetVersion.id).where(
        DatasetVersion.dataset_id == dataset_id,
        DatasetVersion.sha256 == sha256,
    )

    return db.scalar(statement) is not None


def get_next_version_number(
    db: Session,
    *,
    dataset_id: uuid.UUID,
) -> int:
    statement = select(func.max(DatasetVersion.version_number)).where(
        DatasetVersion.dataset_id == dataset_id
    )

    current_max = db.scalar(statement)

    if current_max is None:
        return 1

    return int(current_max) + 1


def create_dataset_version(
    db: Session,
    *,
    dataset_id: uuid.UUID,
    version_id: uuid.UUID,
    version_number: int,
    original_filename: str,
    stored_path: str,
    sha256: str,
    size_bytes: int,
    row_count: int,
    column_count: int,
) -> DatasetVersion:
    version = DatasetVersion(
        id=version_id,
        dataset_id=dataset_id,
        version_number=version_number,
        original_filename=original_filename,
        stored_path=stored_path,
        sha256=sha256,
        size_bytes=size_bytes,
        row_count=row_count,
        column_count=column_count,
        status="ready",
    )

    db.add(version)
    db.commit()
    db.refresh(version)

    return version


def list_datasets_for_project(
    db: Session,
    *,
    project_id: uuid.UUID,
) -> list[
    tuple[
        Dataset,
        DatasetVersion | None,
        int,
    ]
]:
    datasets = list(
        db.scalars(
            select(Dataset)
            .where(Dataset.project_id == project_id)
            .order_by(Dataset.created_at.desc())
        ).all()
    )

    result = []

    for dataset in datasets:
        latest_version = get_latest_dataset_version(
            db,
            dataset_id=dataset.id,
        )

        version_count = count_dataset_versions(
            db,
            dataset_id=dataset.id,
        )

        result.append(
            (
                dataset,
                latest_version,
                version_count,
            )
        )

    return result


def get_dataset_version_for_project(
    db: Session,
    *,
    dataset_version_id: uuid.UUID,
    project_id: uuid.UUID,
) -> DatasetVersion | None:
    statement = (
        select(DatasetVersion)
        .join(
            Dataset,
            Dataset.id == DatasetVersion.dataset_id,
        )
        .where(
            DatasetVersion.id == dataset_version_id,
            Dataset.project_id == project_id,
        )
    )

    return db.scalar(statement)
