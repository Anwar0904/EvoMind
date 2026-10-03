import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.models.project import Project


def create_project(
    db: Session,
    *,
    owner_id: uuid.UUID,
    name: str,
    description: str | None,
) -> Project:
    project = Project(
        owner_id=owner_id,
        name=name.strip(),
        description=description,
    )

    db.add(project)
    db.commit()
    db.refresh(project)

    return project


def list_projects(
    db: Session,
    *,
    owner_id: uuid.UUID,
) -> list[Project]:
    statement = (
        select(Project)
        .where(Project.owner_id == owner_id)
        .order_by(Project.created_at.desc())
    )

    return list(
        db.scalars(statement).all()
    )


def get_project_for_owner(
    db: Session,
    *,
    project_id: uuid.UUID,
    owner_id: uuid.UUID,
) -> Project | None:
    statement = select(Project).where(
        Project.id == project_id,
        Project.owner_id == owner_id,
    )

    return db.scalar(statement)


def update_project(
    db: Session,
    *,
    project: Project,
    name: str | None = None,
    description: str | None = None,
    description_provided: bool = False,
) -> Project:
    if name is not None:
        project.name = name.strip()

    if description_provided:
        project.description = description

    db.commit()
    db.refresh(project)

    return project


def delete_project(
    db: Session,
    *,
    project: Project,
) -> None:
    db.delete(project)
    db.commit()