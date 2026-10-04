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
            "name": "Experiment Test Project",
            "description": "Day 8 experiment tests",
        },
    )

    assert response.status_code == 201
    return response.json()["id"]


def upload_dataset(project_id: str) -> str:
    content = (
        b"age,income,churn\n"
        b"22,30000,0\n"
        b"31,48000,1\n"
        b"45,72000,0\n"
    )

    response = client.post(
        f"/api/v1/projects/{project_id}/datasets",
        data={
            "name": "Experiment Dataset",
        },
        files={
            "file": (
                "experiment.csv",
                io.BytesIO(content),
                "text/csv",
            )
        },
    )

    assert response.status_code == 201

    return response.json()["latest_version"]["id"]


def experiment_payload(
    dataset_version_id: str,
) -> dict:
    return {
        "dataset_version_id": dataset_version_id,
        "pipeline_version_id": str(uuid.uuid4()),
        "evaluation_protocol_id": str(uuid.uuid4()),
        "random_seed": 42,
        "resource_limits": {
            "timeout_seconds": 120,
            "memory_limit_mb": 512,
            "cpu_threads": 1,
        },
        "parent_experiment_ids": [],
        "generation": 0,
        "retry_of_experiment_id": None,
    }


def test_create_list_and_get_experiment():
    register_and_login(
        f"experiment-{uuid.uuid4()}@example.com"
    )

    project_id = create_project()
    dataset_version_id = upload_dataset(project_id)

    response = client.post(
        f"/api/v1/projects/{project_id}/experiments",
        json=experiment_payload(dataset_version_id),
    )

    assert response.status_code == 201

    created = response.json()

    assert created["project_id"] == project_id
    assert (
        created["dataset_version_id"]
        == dataset_version_id
    )
    assert created["status"] == "queued"
    assert created["schema_version"] == "1.0"
    assert created["random_seed"] == 42
    assert created["generation"] == 0
    assert created["started_at"] is None
    assert created["finished_at"] is None

    experiment_id = created["id"]

    response = client.get(
        f"/api/v1/projects/{project_id}/experiments"
    )

    assert response.status_code == 200

    experiments = response.json()

    assert any(
        item["id"] == experiment_id
        for item in experiments
    )

    response = client.get(
        (
            f"/api/v1/projects/{project_id}"
            f"/experiments/{experiment_id}"
        )
    )

    assert response.status_code == 200
    assert response.json()["id"] == experiment_id


def test_experiment_rejects_resource_policy_violation():
    register_and_login(
        f"policy-{uuid.uuid4()}@example.com"
    )

    project_id = create_project()
    dataset_version_id = upload_dataset(project_id)

    payload = experiment_payload(dataset_version_id)
    payload["resource_limits"]["cpu_threads"] = 99

    response = client.post(
        f"/api/v1/projects/{project_id}/experiments",
        json=payload,
    )

    assert response.status_code == 422


def test_experiment_rejects_foreign_dataset_version():
    register_and_login(
        f"owner-a-{uuid.uuid4()}@example.com"
    )

    first_project = create_project()
    foreign_version = upload_dataset(first_project)

    client.post("/api/v1/auth/logout")

    register_and_login(
        f"owner-b-{uuid.uuid4()}@example.com"
    )

    second_project = create_project()

    response = client.post(
        f"/api/v1/projects/{second_project}/experiments",
        json=experiment_payload(foreign_version),
    )

    assert response.status_code == 404
    assert response.json()["detail"] == (
        "Dataset version not found."
    )


def test_unauthenticated_experiment_access_is_rejected():
    client.cookies.clear()

    project_id = uuid.uuid4()

    response = client.get(
        f"/api/v1/projects/{project_id}/experiments"
    )

    assert response.status_code == 401
