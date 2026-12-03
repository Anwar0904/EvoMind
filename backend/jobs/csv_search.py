"""Private local queue. UUID job keys are idempotency keys, not credentials."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator
from typing import Literal

ACTIVE = {'queued', 'running'}


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    # A client-generated UUID identifies one submission and all retries.
    request_id: str = Field(pattern=r'^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$')
    confirmed: Literal[True]
    source_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    target: str = Field(min_length=1, max_length=10000)
    task: Literal['classification', 'regression']
    metric: Literal['f1_macro', 'accuracy', 'rmse', 'mae', 'r2']
    numeric_columns: list[str] = Field(max_length=255)
    strategy: Literal['random', 'mutation_only'] = 'mutation_only'
    max_evaluations: int = Field(default=12, ge=2, le=32)
    fit_timeout: int = Field(default=30, ge=1, le=60)
    search_timeout: int = Field(default=180, ge=1, le=600)


    @field_validator('confirmed', mode='before')
    @classmethod
    def explicit_confirmation(cls, value):
        if value is not True:
            raise ValueError('Explicit boolean confirmation is required.')
        return value


class Busy(Exception):
    pass


@contextmanager
def lock(path):
    """Nonblocking OS lock, released even after a process crash. Never unlink."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as stream:
        if os.name == 'nt':
            import msvcrt
            if os.fstat(stream.fileno()).st_size == 0:
                stream.write(b'0')
                stream.flush()
            stream.seek(0)
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise Busy() from exc
        else:
            import fcntl
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise Busy() from exc
        try:
            yield
        finally:
            if os.name == 'nt':
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_UN)


def write_json(path, payload):
    path = Path(path)
    encoded = json.dumps(payload, allow_nan=False, sort_keys=True).encode()
    fd, name = tempfile.mkstemp(prefix='.state-', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def read_json(path):
    with Path(path).open('rb') as stream:
        raw = stream.read(32 * 1024 * 1024 + 1)
    if len(raw) > 32 * 1024 * 1024:
        raise ValueError('Oversized job record.')
    return json.loads(raw, parse_constant=lambda _: (_ for _ in ()).throw(ValueError('Nonfinite JSON')))


def job_dir(root, identifier):
    path = Path(root) / str(UUID(str(identifier)))
    if not path.is_dir() or path.is_symlink():
        raise FileNotFoundError()
    return path


def public_status(directory):
    state = read_json(directory / 'status.json')
    return {key: state[key] for key in (
        'job_id', 'dataset_id', 'status', 'created_at', 'updated_at', 'detail',
        'actual_fit_evaluations', 'actual_model_calls', 'reserved_test_evaluation')}


def set_status(directory, status, detail, report=None):
    state = read_json(directory / 'status.json')
    state.update(status=status, detail=detail, updated_at=time.time())
    if report is not None:
        state['actual_fit_evaluations'] = report['actual_fit_evaluations']
        state['actual_model_calls'] = report['actual_model_calls']
    write_json(directory / 'status.json', state)


def validate_source(path, request):
    # Full development eligibility, not just the advisory upload check. No fits.
    from backend.ml.selection_metrics import resolve_metric
    resolve_metric(request.task, request.metric)
    if request.task == 'regression':
        from backend.data.regression_csv import prepare_regression_csv
        prepare_regression_csv(path, target_column=request.target, numeric_columns=request.numeric_columns)
    else:
        from backend.data.csv_preparation import prepare_classification_csv
        data = prepare_classification_csv(path, target_column=request.target, numeric_columns=request.numeric_columns)
        if data.assessment['status'] != 'eligible_for_search':
            raise ValueError('Development data requires review.')


def enqueue(root, dataset_id, request, source):
    """Serialize submissions; publish a complete immutable snapshot atomically."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    payload = {'dataset_id': str(dataset_id), 'settings': request.model_dump()}
    with lock(root / '.admission.lock'):
        destination = root / request.request_id
        if destination.exists():
            if destination.is_symlink() or read_json(destination / 'request.json') != payload:
                raise FileExistsError('Idempotency key already used with different settings.')
            return public_status(destination)
        pending = sum(read_json(p / 'status.json')['status'] in ACTIVE
                      for p in root.iterdir() if p.is_dir() and not p.name.startswith('.') and not p.is_symlink())
        if pending >= 4:
            raise Busy()
        temporary = Path(tempfile.mkdtemp(prefix='.submit-', dir=root))
        try:
            # Limit the read again, and hash the exact bytes queued for training.
            with source.open('rb') as stream:
                content = stream.read(10 * 1024 * 1024 + 1)
            if len(content) > 10 * 1024 * 1024 or hashlib.sha256(content).hexdigest() != request.source_sha256:
                raise ValueError('Source changed.')
            snapshot = temporary / 'source.csv'
            snapshot.write_bytes(content)
            validate_source(snapshot, request)
            write_json(temporary / 'request.json', payload)
            now = time.time()
            write_json(temporary / 'status.json', {
                'job_id': request.request_id, 'dataset_id': str(dataset_id), 'status': 'queued',
                'created_at': now, 'updated_at': now, 'detail': 'Waiting for the local search worker.',
                'actual_fit_evaluations': None, 'actual_model_calls': 0,
                'reserved_test_evaluation': 'not_performed'})
            temporary.rename(destination)
        finally:
            if temporary.exists():
                import shutil
                shutil.rmtree(temporary)
        return public_status(destination)
