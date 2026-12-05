"""Explicit final scoring; no export, tuning, or client-selected artifacts."""
import os
from pathlib import Path
from typing import Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, field_validator

from backend.api.routes.searches import search_root
from backend.jobs.csv_search import Busy, job_dir
from backend.jobs.final_evaluation import ROOT, submit, view
from backend.jobs.search_results import ResultsNotReady

router = APIRouter(tags=['CSV final evaluation'])


class Confirmation(BaseModel):
    model_config = ConfigDict(extra='forbid')
    confirmed: Literal[True]

    @field_validator('confirmed', mode='before')
    @classmethod
    def explicit_boolean(cls, value):
        if value is not True:
            raise ValueError('Explicit confirmation is required.')
        return value


def receipt_root() -> Path:
    # Same persistent default stores used by both guided CLI workflows.
    return ROOT / 'artifacts' / 'evaluations'


def respond(identifier, jobs, receipts, start=False):
    try:
        directory = job_dir(jobs, identifier)
        value = submit(directory, receipts) if start else view(directory, receipts)
        return JSONResponse(value, headers={'Cache-Control': 'no-store'})
    except Busy:
        raise HTTPException(409, 'Another final evaluation is active. Check status before retrying.') from None
    except ResultsNotReady:
        raise HTTPException(409, 'Final evaluation requires a completed search with a valid winner.') from None
    except FileNotFoundError:
        raise HTTPException(404, 'Search or saved artifact not found.') from None
    except (OSError, ValueError, KeyError, TypeError, IndexError, OverflowError, AttributeError):
        raise HTTPException(503, 'Final evaluation artifacts are unavailable or inconsistent. Preserve all receipts; do not retry scoring by deleting them.') from None


@router.post('/searches/{job_id}/final-evaluation')
def evaluate(job_id: UUID, body: Confirmation, jobs: Path = Depends(search_root),
             receipts: Path = Depends(receipt_root)):
    if os.name == 'nt':
        raise HTTPException(503, 'Final evaluation currently requires macOS or Linux.')
    return respond(job_id, jobs, receipts, start=True)


@router.get('/searches/{job_id}/final-evaluation')
def status(job_id: UUID, jobs: Path = Depends(search_root), receipts: Path = Depends(receipt_root)):
    return respond(job_id, jobs, receipts)
