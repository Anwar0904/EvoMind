"""Local CSV upload and advisory setup. These routes never start training."""
import csv
import hashlib
import os
from pathlib import Path
import tempfile
from typing import Literal
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool

from backend.data.task_suggestion import read_csv_preview, suggest_task, infer_feature_types
from backend.ml.selection_metrics import METRICS, resolve_metric, metric_direction

router = APIRouter(prefix='/datasets', tags=['Datasets'])
MAX_BYTES = 10 * 1024 * 1024


def upload_root() -> Path:
    """Override this dependency in tests; configure a private local directory."""
    return Path(os.environ.get('EVOMIND_UPLOAD_DIR', 'artifacts/uploads'))


def dataset_path(root: Path, dataset_id: UUID) -> Path:
    path = root / (str(dataset_id) + '.csv')
    if not path.is_file() or path.is_symlink():
        raise HTTPException(404, 'Dataset not found.')
    return path


def parse(path):
    try:
        return read_csv_preview(path)
    except (ValueError, UnicodeError, csv.Error):
        raise HTTPException(422, 'Invalid CSV: use UTF-8, unique nonempty headers, consistent rows, at most 256 columns and 100000 rows.') from None


@router.post('', status_code=201)
async def upload(request: Request, root: Path = Depends(upload_root)):
    """Send CSV bytes as text/csv (not multipart); filenames are not accepted."""
    if request.headers.get('content-type', '').split(';')[0].strip().lower() != 'text/csv':
        raise HTTPException(415, 'Send CSV bytes with Content-Type: text/csv.')
    if request.headers.get('content-encoding', 'identity').lower() != 'identity':
        raise HTTPException(415, 'Compressed uploads are not supported.')
    length = request.headers.get('content-length')
    if length is not None:
        try:
            declared = int(length)
            if declared < 0:
                raise ValueError
        except ValueError:
            raise HTTPException(400, 'Invalid Content-Length.') from None
        if declared > MAX_BYTES:
            raise HTTPException(413, 'CSV exceeds 10 MiB.')
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, temporary = tempfile.mkstemp(prefix='.upload-', dir=root)
    temporary = Path(temporary)
    size = 0
    digest = hashlib.sha256()
    try:
        with os.fdopen(fd, 'wb') as stream:
            async for chunk in request.stream():
                size += len(chunk)
                if size > MAX_BYTES:
                    raise HTTPException(413, 'CSV exceeds 10 MiB.')
                digest.update(chunk)
                await run_in_threadpool(stream.write, chunk)
        names, rows = await run_in_threadpool(parse, temporary)
        identifier = uuid4()
        # Exclusive publication: a collision never replaces an existing dataset.
        await run_in_threadpool(os.link, temporary, root / (str(identifier) + '.csv'))
        return {'dataset_id': str(identifier), 'sha256': digest.hexdigest(),
                'size_bytes': size, 'row_count': len(rows), 'columns': names,
                'training_started': False}
    finally:
        temporary.unlink(missing_ok=True)


class SetupRequest(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    target: str = Field(min_length=1, max_length=10000)
    task: Literal['classification', 'regression'] | None = None
    metric: str | None = Field(default=None, max_length=64)
    numeric_columns: list[str] | None = Field(default=None, max_length=255)


@router.post('/{dataset_id}/setup')
def setup(dataset_id: UUID, body: SetupRequest, root: Path = Depends(upload_root)):
    try:
        names, rows = parse(dataset_path(root, dataset_id))
    except FileNotFoundError:
        raise HTTPException(404, 'Dataset not found.') from None
    if body.target not in names:
        raise HTTPException(422, 'Unknown target column.')
    advice = suggest_task([row[names.index(body.target)] for row in rows])
    if advice['blocked']:
        raise HTTPException(422, advice['reason'])
    try:
        typing = infer_feature_types(names, rows, body.target)
    except ValueError:
        raise HTTPException(422, 'A feature contains a nonfinite numeric value.') from None
    numeric = typing['numeric_columns'] if body.numeric_columns is None else body.numeric_columns
    if len(set(numeric)) != len(numeric) or any(n not in names or n == body.target for n in numeric):
        raise HTTPException(422, 'Numeric columns must be unique, known, and exclude the target.')
    task = body.task or advice['suggested_task']
    if task is None and body.metric is not None:
        raise HTTPException(422, 'Choose a task before choosing a metric.')
    try:
        metric = resolve_metric(task, body.metric) if task else None
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None
    return {'dataset_id': str(dataset_id), 'target': body.target, 'advice': advice,
            'task': task, 'metric': metric,
            'metric_direction': metric_direction(metric) if metric else None,
            'available_metrics': list(METRICS[task]) if task else [],
            'numeric_columns': numeric,
            'categorical_columns': [n for n in names if n != body.target and n not in numeric],
            'notes': typing['notes'], 'requires_confirmation': True,
            'training_started': False}


@router.delete('/{dataset_id}', status_code=204)
def delete_dataset(dataset_id: UUID, root: Path = Depends(upload_root)):
    path = dataset_path(root, dataset_id)
    try:
        path.unlink()
    except FileNotFoundError:
        raise HTTPException(404, 'Dataset not found.') from None
    return Response(status_code=204)
