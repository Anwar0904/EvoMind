import io
import uuid

from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)


def register_and_login(email: str) -> None:
    password = "StrongPassword123!"

    response = client.post(
        "/api/v1/auth/register",
        json={
            "email": email,
            "password": password,
        },
    )
    assert response.status_code == 201

    response = client.post(
        "/api/v1/auth/login",
        json={
            "email": email,
            "password": password,
        },
    )
    assert response.status_code == 200


def create_project() -> str:
    response = client.post(
        "/api/v1/projects",
        json={
            "name": "Dataset Analysis Test",
            "description": "Day 7 integration test",
        },
    )

    assert response.status_code == 201

    return response.json()["id"]


def upload_dataset(project_id: str) -> tuple[str, int]:
    content = (
        b"age,city,income\n"
        b"22,Peshawar,30000\n"
        b"31,Islamabad,48000\n"
        b"45,Peshawar,72000\n"
    )

    response = client.post(
        f"/api/v1/projects/{project_id}/datasets",
        data={
            "name": "Analysis Dataset",
        },
        files={
            "file": (
                "analysis.csv",
                io.BytesIO(content),
                "text/csv",
            )
        },
    )

    assert response.status_code == 201

    payload = response.json()

    return (
        payload["id"],
        payload["latest_version"]["version_number"],
    )


def test_analyze_exact_dataset_version():
    register_and_login(f"analysis-{uuid.uuid4()}@example.com")

    project_id = create_project()

    dataset_id, version_number = upload_dataset(project_id)

    response = client.post(
        (
            f"/api/v1/projects/{project_id}"
            f"/datasets/{dataset_id}"
            f"/versions/{version_number}/analyze"
        )
    )

    assert response.status_code == 200

    result = response.json()

    assert result["schema_version"] == "1.0"
    assert result["row_count"] == 3
    assert result["column_count"] == 3

    assert result["schema"]["numeric_columns"] == [
        "age",
        "income",
    ]

    assert result["schema"]["categorical_columns"] == [
        "city",
    ]

    assert result["quality"]["duplicate_rows"] == 0

    assert "stored_path" not in result


def test_missing_dataset_version_returns_404():
    register_and_login(f"missing-version-{uuid.uuid4()}@example.com")

    project_id = create_project()

    dataset_id, _ = upload_dataset(project_id)

    response = client.post(
        (
            f"/api/v1/projects/{project_id}"
            f"/datasets/{dataset_id}"
            "/versions/999/analyze"
        )
    )

    assert response.status_code == 404
    assert response.json()["detail"] == ("Dataset version not found")


def test_other_user_cannot_analyze_dataset():
    owner_email = f"owner-{uuid.uuid4()}@example.com"
    other_email = f"other-{uuid.uuid4()}@example.com"

    register_and_login(owner_email)

    project_id = create_project()
    dataset_id, version_number = upload_dataset(project_id)

    client.post("/api/v1/auth/logout")

    register_and_login(other_email)

    response = client.post(
        (
            f"/api/v1/projects/{project_id}"
            f"/datasets/{dataset_id}"
            f"/versions/{version_number}/analyze"
        )
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Project not found"
