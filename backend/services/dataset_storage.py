import hashlib
import uuid
from dataclasses import dataclass
from pathlib import Path

from fastapi import UploadFile

from backend.core.config import settings


class DatasetStorageError(ValueError):
    pass


@dataclass(frozen=True)
class StoredUpload:
    path: Path
    size_bytes: int
    sha256: str
    original_filename: str


def safe_original_filename(
    filename: str | None,
) -> str:
    if not filename:
        raise DatasetStorageError(
            "Uploaded file must have a filename."
        )

    safe_name = Path(filename.replace("\\", "/")).name
    if any(ord(character) < 32 or ord(character) == 127 for character in safe_name):
        raise DatasetStorageError("Uploaded filename contains invalid characters.")

    if not safe_name.lower().endswith(".csv"):
        raise DatasetStorageError(
            "Only CSV files are supported."
        )

    return safe_name


async def store_csv_upload(
    *,
    file: UploadFile,
    project_id: uuid.UUID,
    dataset_id: uuid.UUID,
    version_id: uuid.UUID,
) -> StoredUpload:
    original_filename = safe_original_filename(
        file.filename
    )

    max_bytes = (
        settings.max_dataset_upload_mb
        * 1024
        * 1024
    )

    storage_root = Path(
        settings.dataset_storage_path
    )

    target_directory = (
        storage_root
        / str(project_id)
        / str(dataset_id)
    )

    target_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    target_path = (
        target_directory
        / f"{version_id}.csv"
    )

    sha256 = hashlib.sha256()
    size_bytes = 0

    try:
        with target_path.open("wb") as output:
            while True:
                chunk = await file.read(
                    1024 * 1024
                )

                if not chunk:
                    break

                size_bytes += len(chunk)

                if size_bytes > max_bytes:
                    raise DatasetStorageError(
                        (
                            "Dataset exceeds the "
                            f"{settings.max_dataset_upload_mb} MB "
                            "upload limit."
                        )
                    )

                sha256.update(chunk)
                output.write(chunk)

        if size_bytes == 0:
            raise DatasetStorageError(
                "Uploaded file is empty."
            )

        return StoredUpload(
            path=target_path,
            size_bytes=size_bytes,
            sha256=sha256.hexdigest(),
            original_filename=original_filename,
        )

    except Exception:
        target_path.unlink(
            missing_ok=True,
        )
        raise

    finally:
        await file.close()