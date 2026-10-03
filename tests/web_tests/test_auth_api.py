import uuid

from fastapi.testclient import TestClient
from sqlalchemy import delete

from backend.database.session import SessionLocal
from backend.main import app
from backend.models.user import User


client = TestClient(app)


def test_register_login_me_logout_flow() -> None:
    email = f"test-{uuid.uuid4()}@example.com"
    password = "StrongPassword123!"

    try:
        register_response = client.post(
            "/api/v1/auth/register",
            json={
                "email": email,
                "password": password,
            },
        )

        assert register_response.status_code == 201
        assert register_response.json()["email"] == email
        assert "password_hash" not in register_response.json()

        login_response = client.post(
            "/api/v1/auth/login",
            json={
                "email": email,
                "password": password,
            },
        )

        assert login_response.status_code == 200

        me_response = client.get(
            "/api/v1/auth/me"
        )

        assert me_response.status_code == 200
        assert me_response.json()["email"] == email

        logout_response = client.post(
            "/api/v1/auth/logout"
        )

        assert logout_response.status_code == 204

        me_after_logout = client.get(
            "/api/v1/auth/me"
        )

        assert me_after_logout.status_code == 401

    finally:
        with SessionLocal() as db:
            db.execute(
                delete(User).where(
                    User.email == email
                )
            )
            db.commit()