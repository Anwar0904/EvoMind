import uuid
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

from fastapi.testclient import TestClient
from sqlalchemy import event

from backend.database.session import SessionLocal
from backend.main import app
from backend.services.jobs import claim_next_job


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
            "name": "Concurrent Job Test",
            "description": "Day 9 worker claiming",
        },
    )

    assert response.status_code == 201
    return response.json()["id"]


def upload_dataset(project_id: str) -> str:
    response = client.post(
        f"/api/v1/projects/{project_id}/datasets",
        data={
            "name": "Concurrent Dataset",
        },
        files={
            "file": (
                "concurrency.csv",
                (
                    b"age,income,churn\n"
                    b"22,30000,0\n"
                    b"31,48000,1\n"
                    b"45,72000,0\n"
                    b"27,41000,1\n"
                    b"52,83000,0\n"
                    b"36,59000,1\n"
                ),
                "text/csv",
            )
        },
    )

    assert response.status_code == 201

    return response.json()["latest_version"]["id"]


def logistic_pipeline() -> dict:
    return {
        "schema_version": "1.0",
        "task_type": "classification",
        "preprocessing": {
            "numeric": {
                "imputer": "median",
                "scaler": "standard",
            },
            "categorical": {
                "imputer": "most_frequent",
                "encoder": "one_hot",
                "handle_unknown": "ignore",
            },
        },
        "model": {
            "name": "logistic_regression",
            "hyperparameters": {
                "C": 1.0,
                "max_iter": 200,
                "class_weight": None,
            },
        },
    }


def create_research_configuration(
    project_id: str,
    dataset_version_id: str,
) -> tuple[str, str]:
    response = client.post(
        (f"/api/v1/projects/{project_id}" "/research-configurations"),
        json={
            "dataset_version_id": (dataset_version_id),
            "task_type": "classification",
            "target_column": "churn",
            "numeric_columns": [
                "age",
                "income",
            ],
            "categorical_columns": [],
            "pipeline_specification": (logistic_pipeline()),
            "validation_fraction": 0.2,
        },
    )

    assert response.status_code == 201

    payload = response.json()

    return (
        payload["pipeline_version"]["id"],
        payload["evaluation_protocol"]["id"],
    )



def create_experiment(
    project_id: str,
    dataset_version_id: str,
    pipeline_version_id: str,
    evaluation_protocol_id: str,
) -> None:
    response = client.post(
        f"/api/v1/projects/{project_id}/experiments",
        json={
            "dataset_version_id": dataset_version_id,
            "pipeline_version_id": pipeline_version_id,
            "evaluation_protocol_id": evaluation_protocol_id,
            "random_seed": 42,
            "resource_limits": {
                "timeout_seconds": 120,
                "memory_limit_mb": 512,
                "cpu_threads": 1,
            },
            "parent_experiment_ids": [],
            "generation": 0,
            "retry_of_experiment_id": None,
        },
    )

    assert response.status_code == 201


def claim(worker_id: str, barrier: Barrier):
    with SessionLocal() as db:
        connection = db.connection()
        assert connection.dialect.name == "postgresql"

        def hold_claim_lock(conn, cursor, statement, parameters, context, executemany):
            if "FOR UPDATE SKIP LOCKED" in statement:
                # Both workers must select while the other's transaction
                # still holds its row lock, before either can commit.
                barrier.wait(timeout=10)

        event.listen(connection, "after_cursor_execute", hold_claim_lock)
        try:
            job = claim_next_job(db, worker_id=worker_id)
        finally:
            event.remove(connection, "after_cursor_execute", hold_claim_lock)

        return None if job is None else job.id


def test_two_workers_do_not_claim_same_job():
    register_and_login(
        f"concurrency-{uuid.uuid4()}@example.com"
    )

    project_id = create_project()
    dataset_version_id = upload_dataset(project_id)
    pipeline_version_id, evaluation_protocol_id = create_research_configuration(
        project_id,
        dataset_version_id,
    )

    create_experiment(
        project_id,
        dataset_version_id,
        pipeline_version_id,
        evaluation_protocol_id,
    )

    create_experiment(
        project_id,
        dataset_version_id,
        pipeline_version_id,
        evaluation_protocol_id,
    )

    with ThreadPoolExecutor(
        max_workers=2
    ) as executor:
        barrier = Barrier(2)
        results = list(
            executor.map(
                claim,
                [
                    "worker-a",
                    "worker-b",
                ],
                [barrier, barrier],
            )
        )

    claimed = [
        job_id
        for job_id in results
        if job_id is not None
    ]

    assert len(claimed) == 2
    assert len(set(claimed)) == 2
