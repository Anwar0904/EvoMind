"""Confirmed, bounded local search submission and status. No final evaluation."""
import os
from pathlib import Path
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException

from backend.api.routes.datasets import dataset_path, upload_root
from backend.jobs.csv_search import SearchRequest, Busy, enqueue, job_dir, public_status

router = APIRouter(tags=['CSV searches'])


def search_root() -> Path:
    return Path(os.environ.get('EVOMIND_SEARCH_DIR', 'artifacts/search_jobs'))


@router.post('/datasets/{dataset_id}/searches', status_code=202)
def submit(dataset_id: UUID, body: SearchRequest,
           uploads: Path = Depends(upload_root), jobs: Path = Depends(search_root)):
    if os.name == 'nt':
        raise HTTPException(503, 'The local search worker currently requires macOS or Linux.')
    try:
        # Existing keys can be retried even after the upload has been removed.
        existing = jobs / body.request_id
        source = uploads / (str(dataset_id) + '.csv') if existing.exists() else dataset_path(uploads, dataset_id)
        return enqueue(jobs, dataset_id, body, source)
    except Busy:
        raise HTTPException(409, 'Search queue is busy. Retry later with the same request_id.') from None
    except FileExistsError:
        raise HTTPException(409, 'request_id already belongs to another submission.') from None
    except (ValueError, UnicodeError):
        raise HTTPException(422, 'Source hash, metric, feature types or development data are invalid. Review the CSV setup.') from None
    except FileNotFoundError:
        raise HTTPException(404, 'Dataset or job not found.') from None
    except OSError:
        raise HTTPException(503, 'Search storage is unavailable.') from None


@router.get('/searches/{job_id}')
def status(job_id: UUID, jobs: Path = Depends(search_root)):
    try:
        return public_status(job_dir(jobs, job_id))
    except FileNotFoundError:
        raise HTTPException(404, 'Search not found.') from None
    except (OSError, ValueError, KeyError, TypeError):
        raise HTTPException(503, 'Search status is unavailable.') from None


@router.get('/searches/{job_id}/results')
def search_results(job_id: UUID, jobs: Path = Depends(search_root)):
    from fastapi.responses import JSONResponse
    from backend.jobs.search_results import results, ResultsNotReady
    try:
        return JSONResponse(results(job_dir(jobs, job_id)),
                            headers={'Cache-Control': 'no-store'})
    except ResultsNotReady:
        raise HTTPException(409, 'Results require a completed search.') from None
    except FileNotFoundError:
        raise HTTPException(404, 'Search not found.') from None
    except (OSError, ValueError, KeyError, TypeError, IndexError, OverflowError, AttributeError):
        raise HTTPException(503, 'Search results are unavailable or inconsistent.') from None
