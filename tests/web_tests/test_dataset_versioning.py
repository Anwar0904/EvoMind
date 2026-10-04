import io
import uuid

from fastapi.testclient import TestClient
from sqlalchemy import delete, select

from backend.database.session import SessionLocal
from backend.main import app
from backend.models.dataset import Dataset
from backend.models.dataset_version import DatasetVersion
from backend.models.project import Project
from backend.models.user import User


def register_and_login(
    client: TestClient,
    email: str,
) -> None:
    password = "StrongPassword123!"

    register_response = client.post(
        "/api/v1/auth/register",
        json={
            "email": email,
            "password": password,
        },
    )

    assert register_response.status_code == 201

    login_response = client.post(
        "/api/v1/auth/login",
        json={
            "email": email,
            "password": password,
        },
    )

    assert login_response.status_code == 200


def cleanup_user(
    email: str,
) -> None:
    with SessionLocal() as db:
        user = db.scalar(select(User).where(User.email == email))

        if user is None:
            return

        project_ids = list(
            db.scalars(select(Project.id).where(Project.owner_id == user.id)).all()
        )

        if project_ids:
            dataset_ids = list(
                db.scalars(
                    select(Dataset.id).where(Dataset.project_id.in_(project_ids))
                ).all()
            )

            if dataset_ids:
                db.execute(
                    delete(DatasetVersion).where(
                        DatasetVersion.dataset_id.in_(dataset_ids)
                    )
                )

                db.execute(delete(Dataset).where(Dataset.id.in_(dataset_ids)))

            db.execute(delete(Project).where(Project.id.in_(project_ids)))

        db.delete(user)
        db.commit()


def test_dataset_versioning_flow() -> None:
    email = f"versions-{uuid.uuid4()}" "@example.com"

    client = TestClient(app)

    try:
        register_and_login(
            client,
            email,
        )

        project_response = client.post(
            "/api/v1/projects",
            json={
                "name": "Version Test",
                "description": None,
            },
        )

        assert project_response.status_code == 201

        project_id = project_response.json()["id"]

        v1_content = b"a,b,target\n" b"1,2,0\n" b"3,4,1\n"

        dataset_response = client.post(
            (f"/api/v1/projects/" f"{project_id}/datasets"),
            data={"name": "Versioned Dataset"},
            files={
                "file": (
                    "v1.csv",
                    io.BytesIO(v1_content),
                    "text/csv",
                )
            },
        )

        assert dataset_response.status_code == 201

        dataset_id = dataset_response.json()["id"]

        assert dataset_response.json()["latest_version"]["version_number"] == 1

        v2_content = b"a,b,c,target\n" b"1,2,3,0\n" b"4,5,6,1\n" b"7,8,9,0\n"

        v2_response = client.post(
            (f"/api/v1/projects/" f"{project_id}/datasets/" f"{dataset_id}/versions"),
            files={
                "file": (
                    "v2.csv",
                    io.BytesIO(v2_content),
                    "text/csv",
                )
            },
        )

        assert v2_response.status_code == 201

        assert v2_response.json()["version_number"] == 2

        detail_response = client.get(
            (f"/api/v1/projects/" f"{project_id}/datasets/" f"{dataset_id}")
        )

        assert detail_response.status_code == 200

        detail = detail_response.json()

        assert detail["version_count"] == 2

        assert detail["latest_version"]["version_number"] == 2

        assert [version["version_number"] for version in detail["versions"]] == [2, 1]

        exact_version_response = client.get(
            (f"/api/v1/projects/" f"{project_id}/datasets/" f"{dataset_id}/versions/1")
        )

        assert exact_version_response.status_code == 200

        assert exact_version_response.json()["version_number"] == 1

    finally:
        cleanup_user(email)


def test_duplicate_dataset_version_is_rejected() -> None:
    email = f"duplicate-{uuid.uuid4()}" "@example.com"

    client = TestClient(app)

    try:
        register_and_login(
            client,
            email,
        )

        project_response = client.post(
            "/api/v1/projects",
            json={
                "name": "Duplicate Test",
                "description": None,
            },
        )

        project_id = project_response.json()["id"]

        csv_content = b"a,b,target\n" b"1,2,0\n" b"3,4,1\n"

        dataset_response = client.post(
            (f"/api/v1/projects/" f"{project_id}/datasets"),
            data={"name": "Duplicate Dataset"},
            files={
                "file": (
                    "first.csv",
                    io.BytesIO(csv_content),
                    "text/csv",
                )
            },
        )

        dataset_id = dataset_response.json()["id"]

        duplicate_response = client.post(
            (f"/api/v1/projects/" f"{project_id}/datasets/" f"{dataset_id}/versions"),
            files={
                "file": (
                    "different-name.csv",
                    io.BytesIO(csv_content),
                    "text/csv",
                )
            },
        )

        assert duplicate_response.status_code == 409

        detail_response = client.get(
            (f"/api/v1/projects/" f"{project_id}/datasets/" f"{dataset_id}")
        )

        assert detail_response.json()["version_count"] == 1

    finally:
        cleanup_user(email)
