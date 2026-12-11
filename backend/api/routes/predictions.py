"""Transient CSV prediction with a completed local export."""
import os
from pathlib import Path
import subprocess
from uuid import UUID
from zipfile import BadZipFile

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool
from backend.api.routes.final_evaluation import receipt_root
from backend.api.routes.searches import search_root
from backend.jobs.csv_search import Busy, job_dir
from backend.jobs.csv_prediction import InvalidCSV, run, schema
from backend.jobs.search_results import ResultsNotReady

router = APIRouter(tags=['CSV predictions'])
MAX_BYTES = 10 * 1024 * 1024


def respond(identifier, jobs, receipts, content=None):
    try:
        directory = job_dir(jobs, identifier)
        result = schema(directory, receipts) if content is None else run(directory, receipts, content)
        return JSONResponse(result, headers={'Cache-Control': 'no-store'})
    except InvalidCSV as exc:
        raise HTTPException(422, str(exc)) from None
    except Busy:
        raise HTTPException(409, 'Another prediction is running. Wait before trying again.') from None
    except ResultsNotReady:
        raise HTTPException(409, 'Prediction requires a valid completed model export.') from None
    except FileNotFoundError:
        raise HTTPException(404, 'Search or saved model not found.') from None
    except subprocess.TimeoutExpired:
        raise HTTPException(504, 'Prediction timed out. No training was performed.') from None
    except (OSError, ValueError, KeyError, TypeError, IndexError, OverflowError, AttributeError, RuntimeError, BadZipFile):
        raise HTTPException(503, 'Prediction is unavailable. Check the saved export and compatible runtime; preserve model files and receipts.') from None


@router.get('/searches/{job_id}/prediction-schema')
def prediction_schema(job_id: UUID, jobs: Path = Depends(search_root), receipts: Path = Depends(receipt_root)):
    return respond(job_id, jobs, receipts)


@router.post('/searches/{job_id}/predictions')
async def predict(job_id: UUID, request: Request, jobs: Path = Depends(search_root), receipts: Path = Depends(receipt_root)):
    if os.name == 'nt':
        raise HTTPException(503, 'Web prediction currently requires macOS or Linux.')
    if request.headers.get('x-evomind-predict-confirmed') != 'true':
        raise HTTPException(422, 'Explicit prediction confirmation is required.')
    if request.headers.get('content-type', '').split(';')[0].strip().lower() != 'text/csv':
        raise HTTPException(415, 'Send CSV bytes as text/csv.')
    if request.headers.get('content-encoding', 'identity').lower() != 'identity':
        raise HTTPException(415, 'Compressed CSV is not supported.')
    length = request.headers.get('content-length')
    if length is not None:
        if not length.isascii() or not length.isdecimal():
            raise HTTPException(400, 'Invalid Content-Length.')
        if int(length) > MAX_BYTES:
            raise HTTPException(413, 'CSV exceeds 10 MiB.')
    content = bytearray()
    async for chunk in request.stream():
        if len(content) + len(chunk) > MAX_BYTES:
            raise HTTPException(413, 'CSV exceeds 10 MiB.')
        content.extend(chunk)
    if not content:
        raise HTTPException(422, 'CSV is empty.')
    return await run_in_threadpool(respond, job_id, jobs, receipts, bytes(content))
