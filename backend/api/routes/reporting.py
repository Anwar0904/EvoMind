import json
import uuid

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import Response
from sqlalchemy.orm import Session

from backend.api.dependencies import get_current_user
from backend.database.dependencies import get_db
from backend.models.user import User
from backend.schemas.project_reporting import ProjectReport
from backend.services.project_reporting import build_project_report
from backend.services.projects import get_project_for_owner


router = APIRouter(prefix="/projects/{project_id}/report", tags=["reporting"])


@router.get("", response_model=ProjectReport)
def get_project_report_route(
    project_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    project = get_project_for_owner(db, project_id=project_id, owner_id=current_user.id)
    if project is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Project not found.")
    return build_project_report(db, project=project)


@router.get("/export", response_class=Response)
def export_project_report_route(
    project_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    project = get_project_for_owner(db, project_id=project_id, owner_id=current_user.id)
    if project is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Project not found.")
    report = build_project_report(db, project=project)
    content = json.dumps(report.model_dump(mode="json"), indent=2, ensure_ascii=False, allow_nan=False)
    return Response(
        content=content,
        media_type="application/json",
        headers={
            "Content-Disposition": f'attachment; filename="evomind-project-{project.id}-report.json"',
            "Cache-Control": "no-store",
        },
    )
