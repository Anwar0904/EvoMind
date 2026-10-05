import io
import uuid
from datetime import datetime, timezone

from fastapi.testclient import TestClient
from sqlalchemy import select

from backend.core.config import settings
from backend.database.session import SessionLocal
from backend.experiments.storage import (
    LocalExperimentStore,
)
from backend.main import app
from backend.models.job import Job
from backend.workers.experiment_worker import (
    process_next_job,
)
from backend.workers.research_job_executor import (
    execute_research_job,
)


client = TestClient(app)


def register_and_login():
    password = "StrongPassword123!"

    email = (
        f"result-api-{uuid.uuid4()}"
        "@example.com"
    )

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


def pipeline_specification():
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


def create_experiment() -> tuple[str, str]:
    project_response = client.post(
        "/api/v1/projects",
        json={
            "name": "Result API Test",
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

    content = (
        b"age,income,city,churn\n"
        b"22,30000,Peshawar,0\n"
        b"24,32000,Swat,0\n"
        b"28,37000,Peshawar,0\n"
        b"33,46000,Islamabad,0\n"
        b"38,55000,Swat,0\n"
        b"43,63000,Peshawar,0\n"
        b"29,41000,Islamabad,1\n"
        b"34,50000,Peshawar,1\n"
        b"39,58000,Swat,1\n"
        b"45,69000,Islamabad,1\n"
        b"51,79000,Peshawar,1\n"
        b"57,88000,Swat,1\n"
    )

    dataset = client.post(
        (
            f"/api/v1/projects/{project_id}"
            "/datasets"
        ),
        data={
            "name": "Result Dataset",
        },
        files={
            "file": (
                "result.csv",
                io.BytesIO(content),
                "text/csv",
            )
        },
    )

    assert dataset.status_code == 201

    dataset_version_id = (
        dataset.json()[
            "latest_version"
        ]["id"]
    )

    configuration = client.post(
        (
            f"/api/v1/projects/{project_id}"
            "/research-configurations"
        ),
        json={
            "dataset_version_id": (
                dataset_version_id
            ),
            "task_type": "classification",
            "target_column": "churn",
            "numeric_columns": [
                "age",
                "income",
            ],
            "categorical_columns": [
                "city",
            ],
            "pipeline_specification": (
                pipeline_specification()
            ),
            "validation_fraction": 0.25,
        },
    )

    assert (
        configuration.status_code
        == 201
    )

    config = configuration.json()

    experiment = client.post(
        (
            f"/api/v1/projects/{project_id}"
            "/experiments"
        ),
        json={
            "dataset_version_id": (
                dataset_version_id
            ),
            "pipeline_version_id": (
                config[
                    "pipeline_version"
                ]["id"]
            ),
            "evaluation_protocol_id": (
                config[
                    "evaluation_protocol"
                ]["id"]
            ),
            "random_seed": 42,
            "resource_limits": {
                "timeout_seconds": 30,
                "memory_limit_mb": 512,
                "cpu_threads": 1,
            },
            "parent_experiment_ids": [],
            "generation": 0,
            "retry_of_experiment_id": None,
        },
    )

    assert (
        experiment.status_code
        == 201
    )

    return (
        project_id,
        experiment.json()["id"],
    )


def test_result_endpoint_reports_pending_state(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        settings,
        "experiment_result_storage_path",
        str(tmp_path / "results"),
    )

    register_and_login()

    (
        project_id,
        experiment_id,
    ) = create_experiment()

    response = client.get(
        (
            f"/api/v1/projects/{project_id}"
            f"/experiments/{experiment_id}"
            "/result"
        )
    )

    assert response.status_code == 200

    payload = response.json()

    assert payload[
        "experiment_status"
    ] == "queued"

    assert payload[
        "job_status"
    ] == "queued"

    assert (
        payload["result_available"]
        is False
    )

    assert payload["result"] is None
    assert payload["job_error"] is None


def test_result_endpoint_returns_real_metrics(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        settings,
        "experiment_result_storage_path",
        str(tmp_path / "results"),
    )

    register_and_login()

    (
        project_id,
        experiment_id,
    ) = create_experiment()

    with SessionLocal() as db:
        job = db.scalar(
            select(Job).where(
                Job.experiment_id
                == uuid.UUID(
                    experiment_id
                )
            )
        )

        assert job is not None

        job.available_at = datetime(
            1970,
            1,
            1,
            tzinfo=timezone.utc,
        )

        db.commit()

    processed = process_next_job(
        worker_id=(
            "result-api-worker"
        ),
        executor=execute_research_job,
    )

    assert processed is True

    response = client.get(
        (
            f"/api/v1/projects/{project_id}"
            f"/experiments/{experiment_id}"
            "/result"
        )
    )

    assert response.status_code == 200

    payload = response.json()

    assert payload[
        "experiment_status"
    ] == "completed"

    assert payload[
        "job_status"
    ] == "completed"

    assert (
        payload["result_available"]
        is True
    )

    result = payload["result"]

    assert result is not None
    assert result["status"] == "completed"

    metrics = result[
        "validation_metrics"
    ]

    assert metrics is not None

    assert set(metrics) == {
        "accuracy",
        "f1_macro",
    }

    assert (
        0.0
        <= metrics["accuracy"]
        <= 1.0
    )

    assert (
        0.0
        <= metrics["f1_macro"]
        <= 1.0
    )

    assert (
        result["duration_seconds"]
        >= 0
    )


def test_other_user_cannot_read_result(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        settings,
        "experiment_result_storage_path",
        str(tmp_path / "results"),
    )

    register_and_login()

    (
        project_id,
        experiment_id,
    ) = create_experiment()

    client.post(
        "/api/v1/auth/logout"
    )

    register_and_login()

    response = client.get(
        (
            f"/api/v1/projects/{project_id}"
            f"/experiments/{experiment_id}"
            "/result"
        )
    )

    assert response.status_code == 404
    assert response.json()["detail"] == (
        "Project not found"
    )
