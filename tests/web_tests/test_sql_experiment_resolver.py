import io
import uuid

from fastapi.testclient import TestClient

from backend.database.session import SessionLocal
from backend.integrations.sql_experiment_resolver import (
    SQLExperimentResolver,
)
from backend.main import app

client = TestClient(app)


def register_and_login(email: str):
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


def test_sql_resolver_returns_real_research_inputs():
    register_and_login(f"resolver-{uuid.uuid4()}@example.com")

    project = client.post(
        "/api/v1/projects",
        json={
            "name": "Resolver Test",
            "description": None,
        },
    )

    assert project.status_code == 201
    project_id = project.json()["id"]

    dataset = client.post(
        f"/api/v1/projects/{project_id}/datasets",
        data={"name": "Resolver Dataset"},
        files={
            "file": (
                "resolver.csv",
                io.BytesIO(
                    b"age,income,city,churn\n"
                    b"22,30000,Peshawar,0\n"
                    b"31,48000,Islamabad,1\n"
                    b"45,72000,Peshawar,0\n"
                    b"27,41000,Swat,1\n"
                    b"52,83000,Islamabad,0\n"
                    b"36,59000,Peshawar,1\n"
                ),
                "text/csv",
            )
        },
    )

    assert dataset.status_code == 201

    dataset_version_id = dataset.json()["latest_version"]["id"]

    configuration = client.post(
        (f"/api/v1/projects/{project_id}" "/research-configurations"),
        json={
            "dataset_version_id": (dataset_version_id),
            "task_type": "classification",
            "target_column": "churn",
            "numeric_columns": [
                "age",
                "income",
            ],
            "categorical_columns": [
                "city",
            ],
            "pipeline_specification": {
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
            },
            "validation_fraction": 0.2,
        },
    )

    assert configuration.status_code == 201

    config = configuration.json()

    pipeline_id = config["pipeline_version"]["id"]

    evaluation_id = config["evaluation_protocol"]["id"]

    with SessionLocal() as db:
        resolver = SQLExperimentResolver(
            db,
            project_id=uuid.UUID(project_id),
            dataset_version_id=uuid.UUID(dataset_version_id),
        )

        dataset_inputs = resolver.get_dataset(dataset_version_id)

        pipeline = resolver.get_pipeline(pipeline_id)

        evaluation = resolver.get_evaluation(evaluation_id)

        assert dataset_inputs.version_id == (dataset_version_id)

        assert list(dataset_inputs.X.columns) == [
            "age",
            "income",
            "city",
        ]

        assert dataset_inputs.numeric_columns == [
            "age",
            "income",
        ]

        assert dataset_inputs.categorical_columns == ["city"]

        assert len(dataset_inputs.y) == 6

        assert pipeline.version_id == (pipeline_id)

        assert pipeline.specification["model"]["name"] == "logistic_regression"

        assert evaluation.version_id == (evaluation_id)

        assert evaluation.validation_fraction == (0.2)
