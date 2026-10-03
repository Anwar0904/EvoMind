import uuid
from sqlalchemy import delete, select
from fastapi.testclient import TestClient
from sqlalchemy import delete

from backend.database.session import SessionLocal
from backend.main import app
from backend.models.project import Project
from backend.models.user import User


def register_and_login(
    client: TestClient,
    email: str,
    password: str = "StrongPassword123!",
) -> None:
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


def cleanup_users(*emails: str) -> None:
    with SessionLocal() as db:
        users = list(
            db.scalars(
                select(User).where(
                    User.email.in_(emails)
                )
            ).all()
        )

        user_ids = [
            user.id
            for user in users
        ]

        if user_ids:
            db.execute(
                delete(Project).where(
                    Project.owner_id.in_(user_ids)
                )
            )

            db.execute(
                delete(User).where(
                    User.id.in_(user_ids)
                )
            )

            db.commit()


def test_project_crud_flow() -> None:
    email = f"project-{uuid.uuid4()}@example.com"

    client = TestClient(app)

    try:
        register_and_login(
            client,
            email,
        )

        create_response = client.post(
            "/api/v1/projects",
            json={
                "name": "Test Project",
                "description": "Day 4 project",
            },
        )

        assert create_response.status_code == 201

        project = create_response.json()
        project_id = project["id"]

        list_response = client.get(
            "/api/v1/projects"
        )

        assert list_response.status_code == 200
        assert len(list_response.json()) == 1

        get_response = client.get(
            f"/api/v1/projects/{project_id}"
        )

        assert get_response.status_code == 200
        assert get_response.json()["name"] == "Test Project"

        update_response = client.patch(
            f"/api/v1/projects/{project_id}",
            json={
                "name": "Updated Project",
            },
        )

        assert update_response.status_code == 200
        assert (
            update_response.json()["name"]
            == "Updated Project"
        )

        delete_response = client.delete(
            f"/api/v1/projects/{project_id}"
        )

        assert delete_response.status_code == 204

        missing_response = client.get(
            f"/api/v1/projects/{project_id}"
        )

        assert missing_response.status_code == 404

    finally:
        cleanup_users(email)


def test_user_cannot_access_another_users_project() -> None:
    owner_email = (
        f"owner-{uuid.uuid4()}@example.com"
    )

    other_email = (
        f"other-{uuid.uuid4()}@example.com"
    )

    owner_client = TestClient(app)
    other_client = TestClient(app)

    try:
        register_and_login(
            owner_client,
            owner_email,
        )

        create_response = owner_client.post(
            "/api/v1/projects",
            json={
                "name": "Private Project",
                "description": "Owner only",
            },
        )

        assert create_response.status_code == 201

        project_id = create_response.json()["id"]

        register_and_login(
            other_client,
            other_email,
        )

        list_response = other_client.get(
            "/api/v1/projects"
        )

        assert list_response.status_code == 200
        assert list_response.json() == []

        get_response = other_client.get(
            f"/api/v1/projects/{project_id}"
        )

        assert get_response.status_code == 404

        update_response = other_client.patch(
            f"/api/v1/projects/{project_id}",
            json={
                "name": "Unauthorized Update",
            },
        )

        assert update_response.status_code == 404

        delete_response = other_client.delete(
            f"/api/v1/projects/{project_id}"
        )

        assert delete_response.status_code == 404

        owner_get_response = owner_client.get(
            f"/api/v1/projects/{project_id}"
        )

        assert owner_get_response.status_code == 200
        assert (
            owner_get_response.json()["name"]
            == "Private Project"
        )

    finally:
        cleanup_users(
            owner_email,
            other_email,
        )
        
        
        