import io
import uuid

from fastapi.testclient import TestClient
from sqlalchemy import delete, select

from backend.database.session import SessionLocal
from backend.main import app
from backend.models.dataset import Dataset
from backend.models.dataset_version import (
    DatasetVersion,
)
from backend.models.project import Project
from backend.models.user import User


def register_and_login(
    client: TestClient,
    email: str,
) -> None:
    password = "StrongPassword123!"

    assert (
        client.post(
            "/api/v1/auth/register",
            json={
                "email": email,
                "password": password,
            },
        ).status_code
        == 201
    )

    assert (
        client.post(
            "/api/v1/auth/login",
            json={
                "email": email,
                "password": password,
            },
        ).status_code
        == 200
    )


def cleanup_user(email: str) -> None:
    with SessionLocal() as db:
        user = db.scalar(
            select(User).where(
                User.email == email
            )
        )

        if user is None:
            return

        project_ids = list(
            db.scalars(
                select(Project.id).where(
                    Project.owner_id
                    == user.id
                )
            ).all()
        )

        if project_ids:
            dataset_ids = list(
                db.scalars(
                    select(Dataset.id).where(
                        Dataset.project_id.in_(
                            project_ids
                        )
                    )
                ).all()
            )

            if dataset_ids:
                db.execute(
                    delete(
                        DatasetVersion
                    ).where(
                        DatasetVersion.dataset_id.in_(
                            dataset_ids
                        )
                    )
                )

                db.execute(
                    delete(Dataset).where(
                        Dataset.id.in_(
                            dataset_ids
                        )
                    )
                )

            db.execute(
                delete(Project).where(
                    Project.id.in_(
                        project_ids
                    )
                )
            )

        db.delete(user)
        db.commit()


def test_dataset_upload_and_list() -> None:
    email = (
        f"dataset-{uuid.uuid4()}"
        "@example.com"
    )

    client = TestClient(app)

    try:
        register_and_login(
            client,
            email,
        )

        project_response = client.post(
            "/api/v1/projects",
            json={
                "name": "Dataset Test",
                "description": None,
            },
        )

        assert (
            project_response.status_code
            == 201
        )

        project_id = (
            project_response.json()["id"]
        )

        csv_content = (
            b"age,income,churn\n"
            b"22,30000,0\n"
            b"45,72000,1\n"
        )

        upload_response = client.post(
            (
                f"/api/v1/projects/"
                f"{project_id}/datasets"
            ),
            data={
                "name":
                    "Customer Churn Dataset"
            },
            files={
                "file": (
                    "churn.csv",
                    io.BytesIO(
                        csv_content
                    ),
                    "text/csv",
                )
            },
        )

        assert (
            upload_response.status_code
            == 201
        )

        data = upload_response.json()

        assert (
            data["name"]
            == "Customer Churn Dataset"
        )

        assert (
            data["latest_version"][
                "row_count"
            ]
            == 2
        )

        assert (
            data["latest_version"][
                "column_count"
            ]
            == 3
        )

        assert (
            data["latest_version"][
                "version_number"
            ]
            == 1
        )

        list_response = client.get(
            (
                f"/api/v1/projects/"
                f"{project_id}/datasets"
            )
        )

        assert list_response.status_code == 200
        assert len(
            list_response.json()
        ) == 1

    finally:
        cleanup_user(email)
        
        
        