import csv
from dataclasses import dataclass
from pathlib import Path

class DatasetValidationError(ValueError):
    pass

@dataclass(frozen=True)
class CSVMetadata:
    row_count: int
    column_count: int


def validate_csv_file(
    path: Path,
) -> CSVMetadata:
    try:
        with path.open(
            "r",
            encoding="utf-8-sig",
            newline="",
        ) as file:
            reader = csv.reader(file)

            try:
                header = next(reader)
            except StopIteration as exc:
                raise DatasetValidationError("CSV file is empty.") from exc

            if not header:
                raise DatasetValidationError("CSV header is missing.")

            normalized_headers = [column.strip() for column in header]

            if any(not column for column in normalized_headers):
                raise DatasetValidationError("CSV contains an empty column name.")

            if len(set(normalized_headers)) != len(normalized_headers):
                raise DatasetValidationError("CSV contains duplicate column names.")

            expected_columns = len(header)
            row_count = 0

            for row_number, row in enumerate(
                reader,
                start=2,
            ):
                if len(row) != expected_columns:
                    raise DatasetValidationError(
                        (
                            "CSV row "
                            f"{row_number} has "
                            f"{len(row)} columns; "
                            f"expected {expected_columns}."
                        )
                    )

                row_count += 1

            if row_count == 0:
                raise DatasetValidationError("CSV must contain at least one data row.")

            return CSVMetadata(
                row_count=row_count,
                column_count=expected_columns,
            )

    except UnicodeDecodeError as exc:
        raise DatasetValidationError(
            "CSV must use UTF-8 compatible text encoding."
        ) from exc

    except csv.Error as exc:
        raise DatasetValidationError("CSV file is malformed.") from exc
