from pathlib import Path

import pytest

from backend.services.dataset_validation import (
    DatasetValidationError,
    validate_csv_file,
)


def test_valid_csv(tmp_path: Path) -> None:
    path = tmp_path / "valid.csv"

    path.write_text(
        "a,b\n1,2\n3,4\n",
        encoding="utf-8",
    )

    metadata = validate_csv_file(path)

    assert metadata.row_count == 2
    assert metadata.column_count == 2


def test_csv_with_inconsistent_columns_fails(
    tmp_path: Path,
) -> None:
    path = tmp_path / "bad.csv"

    path.write_text(
        "a,b\n1,2\n3\n",
        encoding="utf-8",
    )

    with pytest.raises(
        DatasetValidationError
    ):
        validate_csv_file(path)


def test_duplicate_headers_fail(
    tmp_path: Path,
) -> None:
    path = tmp_path / "duplicate.csv"

    path.write_text(
        "a,a\n1,2\n",
        encoding="utf-8",
    )

    with pytest.raises(
        DatasetValidationError
    ):
        validate_csv_file(path)