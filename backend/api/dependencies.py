import uuid

from fastapi import Depends, HTTPException, Request, status
from sqlalchemy.orm import Session

from backend.core.config import settings
from backend.core.security import decode_access_token
from backend.database.dependencies import get_db
from backend.models.user import User
from backend.models.project import Project
from backend.services.projects import get_project_for_owner


def get_current_user(
    request: Request,
    db: Session = Depends(get_db),
) -> User:
    token = request.cookies.get(
        settings.auth_cookie_name
    )

    if token is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required",
        )

    user_id = decode_access_token(token)

    if user_id is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired authentication",
        )

    user = db.get(User, user_id)

    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User no longer exists",
        )

    return user


def require_owned_project(
    db: Session,
    *,
    project_id: uuid.UUID,
    owner_id: uuid.UUID,
    detail: str = "Project not found",
) -> Project:
    project = get_project_for_owner(db, project_id=project_id, owner_id=owner_id)
    if project is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=detail)
    return project
