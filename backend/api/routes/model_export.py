"""Local model export; no arbitrary paths, model uploads, prediction or promotion."""
import os
from pathlib import Path
from uuid import UUID
from zipfile import BadZipFile

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse, Response

from backend.api.routes.final_evaluation import Confirmation, receipt_root
from backend.api.routes.searches import search_root
from backend.jobs.csv_search import Busy, job_dir
from backend.jobs.model_export import submit, view, download
from backend.jobs.search_results import ResultsNotReady

router = APIRouter(tags=['CSV model export'])


def respond(identifier, jobs, receipts, operation):
    try:
        directory = job_dir(jobs, identifier)
        if operation == 'download':
            raw, state = download(directory, receipts)
            return Response(raw, media_type='application/zip', headers={
                'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff',
                'X-Artifact-SHA256': state['bundle_sha256'],
                'Content-Disposition': f'attachment; filename="evomind-{identifier}.zip"'})
        value = submit(directory, receipts) if operation == 'start' else view(directory, receipts)
        return JSONResponse(value, headers={'Cache-Control': 'no-store'})
    except Busy:
        raise HTTPException(409, 'Another export is active. Check saved export status.') from None
    except ResultsNotReady:
        raise HTTPException(409, 'Export requires a completed search and valid final evaluation; download requires a completed export.') from None
    except FileNotFoundError:
        raise HTTPException(404, 'Search or saved artifact not found.') from None
    except (OSError, ValueError, KeyError, TypeError, IndexError, OverflowError, AttributeError, BadZipFile):
        raise HTTPException(503, 'Export artifacts are unavailable or inconsistent. Preserve journals and receipts; do not delete them to retry.') from None


@router.post('/searches/{job_id}/model-export')
def export_model(job_id: UUID, body: Confirmation, jobs: Path = Depends(search_root),
                 receipts: Path = Depends(receipt_root)):
    if os.name == 'nt':
        raise HTTPException(503, 'Model export currently requires macOS or Linux.')
    return respond(job_id, jobs, receipts, 'start')


@router.get('/searches/{job_id}/model-export')
def export_status(job_id: UUID, jobs: Path = Depends(search_root),
                  receipts: Path = Depends(receipt_root)):
    return respond(job_id, jobs, receipts, 'status')


@router.get('/searches/{job_id}/model-export/download')
def export_download(job_id: UUID, jobs: Path = Depends(search_root),
                    receipts: Path = Depends(receipt_root)):
    return respond(job_id, jobs, receipts, 'download')
