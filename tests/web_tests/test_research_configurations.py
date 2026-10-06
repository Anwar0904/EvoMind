import io
import uuid

from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)


def register_and_login(
    email: str,
) -> None:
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
            "name": ("Research Configuration Test"),
            "description": ("Persistent ML configuration"),
        },
    )

    assert response.status_code == 201

    return response.json()["id"]


def upload_dataset(
    project_id: str,
) -> str:
    content = (
        b"age,income,city,churn\n"
        b"22,30000,Peshawar,0\n"
        b"31,48000,Islamabad,1\n"
        b"45,72000,Peshawar,0\n"
        b"27,41000,Islamabad,1\n"
        b"52,83000,Islamabad,0\n"
        b"36,59000,Peshawar,1\n"
    )

    response = client.post(
        f"/api/v1/projects/{project_id}/datasets",
        data={
            "name": "Research Dataset",
        },
        files={
            "file": (
                "research.csv",
                io.BytesIO(content),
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
                "imputer": ("most_frequent"),
                "encoder": "one_hot",
                "handle_unknown": "ignore",
            },
        },
        "model": {
            "name": ("logistic_regression"),
            "hyperparameters": {
                "C": 1.0,
                "max_iter": 200,
                "class_weight": None,
            },
        },
    }


def configuration_payload(
    dataset_version_id: str,
) -> dict:
    return {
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
        "pipeline_specification": (logistic_pipeline()),
        "validation_fraction": 0.2,
    }


def test_create_and_get_research_configuration():
    register_and_login(f"research-config-{uuid.uuid4()}@example.com")

    project_id = create_project()

    dataset_version_id = upload_dataset(project_id)

    response = client.post(
        (f"/api/v1/projects/{project_id}" "/research-configurations"),
        json=configuration_payload(dataset_version_id),
    )

    assert response.status_code == 201

    created = response.json()

    ml = created["ml_configuration"]

    pipeline = created["pipeline_version"]

    evaluation = created["evaluation_protocol"]

    assert ml["dataset_version_id"] == dataset_version_id

    assert ml["task_type"] == ("classification")

    assert ml["target_column"] == ("churn")

    assert ml["numeric_columns"] == [
        "age",
        "income",
    ]

    assert ml["categorical_columns"] == ["city"]

    assert pipeline["specification"]["model"]["name"] == "logistic_regression"

    assert evaluation["validation_fraction"] == 0.2

    response = client.get(
        (
            f"/api/v1/projects/{project_id}"
            "/research-configurations/"
            f"{dataset_version_id}"
        )
    )

    assert response.status_code == 200

    bundle = response.json()

    assert bundle["ml_configuration"]["id"] == ml["id"]

    assert any(item["id"] == pipeline["id"] for item in bundle["pipeline_versions"])

    assert any(
        item["id"] == evaluation["id"] for item in bundle["evaluation_protocols"]
    )


def test_rejects_incomplete_categorical_selection():
    register_and_login(f"categorical-{uuid.uuid4()}@example.com")

    project_id = create_project()

    dataset_version_id = upload_dataset(project_id)

    payload = configuration_payload(dataset_version_id)

    payload["categorical_columns"] = []

    response = client.post(
        (f"/api/v1/projects/{project_id}" "/research-configurations"),
        json=payload,
    )

    assert response.status_code == 422

    assert "Categorical columns must contain exactly" in response.json()["detail"]


def test_rejects_invalid_pipeline():
    register_and_login(f"pipeline-{uuid.uuid4()}@example.com")

    project_id = create_project()

    dataset_version_id = upload_dataset(project_id)

    payload = configuration_payload(dataset_version_id)

    payload["pipeline_specification"]["model"]["hyperparameters"]["C"] = 0

    response = client.post(
        (f"/api/v1/projects/{project_id}" "/research-configurations"),
        json=payload,
    )

    assert response.status_code == 422

    assert "Invalid pipeline specification" in response.json()["detail"]


def test_immutable_dataset_configuration_conflict():
    register_and_login(f"immutable-{uuid.uuid4()}@example.com")

    project_id = create_project()

    dataset_version_id = upload_dataset(project_id)

    first = client.post(
        (f"/api/v1/projects/{project_id}" "/research-configurations"),
        json=configuration_payload(dataset_version_id),
    )

    assert first.status_code == 201

    changed = configuration_payload(dataset_version_id)

    changed["target_column"] = "city"
    changed["validation_fraction"] = 0.5

    changed["numeric_columns"] = [
        "age",
        "income",
    ]

    changed["categorical_columns"] = ["churn"]

    second = client.post(
        (f"/api/v1/projects/{project_id}" "/research-configurations"),
        json=changed,
    )

    assert second.status_code == 409


def test_foreign_dataset_version_is_hidden():
    register_and_login(f"config-owner-a-{uuid.uuid4()}@example.com")

    first_project = create_project()

    foreign_version = upload_dataset(first_project)

    client.post("/api/v1/auth/logout")

    register_and_login(f"config-owner-b-{uuid.uuid4()}@example.com")

    second_project = create_project()

    response = client.post(
        (f"/api/v1/projects/{second_project}" "/research-configurations"),
        json=configuration_payload(foreign_version),
    )

    assert response.status_code == 404

    assert response.json()["detail"] == ("Dataset version not found.")


def test_rejects_target_with_singleton_classes():
    register_and_login(
        f"singleton-target-{uuid.uuid4()}@example.com"
    )

    project_id = create_project()

    content = (
        b"feature,target\n"
        b"1,10.1\n"
        b"2,10.2\n"
        b"3,10.3\n"
        b"4,10.4\n"
        b"5,10.5\n"
        b"6,10.6\n"
    )

    response = client.post(
        f"/api/v1/projects/{project_id}/datasets",
        data={"name": "Continuous Target"},
        files={
            "file": (
                "continuous.csv",
                io.BytesIO(content),
                "text/csv",
            )
        },
    )

    assert response.status_code == 201

    dataset_version_id = response.json()[
        "latest_version"
    ]["id"]

    response = client.post(
        (
            f"/api/v1/projects/{project_id}"
            "/research-configurations"
        ),
        json={
            "dataset_version_id": dataset_version_id,
            "task_type": "classification",
            "target_column": "target",
            "numeric_columns": ["feature"],
            "categorical_columns": [],
            "pipeline_specification": (
                logistic_pipeline()
            ),
            "validation_fraction": 0.2,
        },
    )

    assert response.status_code == 422

    assert "classification" in (
        response.json()["detail"].lower()
    )

    assert "Each class needs at least two rows" in response.json()["detail"]
    bundle = client.get(
        f"/api/v1/projects/{project_id}/research-configurations/{dataset_version_id}"
    )
    assert bundle.status_code == 404


def test_rejects_split_too_small_to_include_every_class():
    register_and_login(f"small-split-{uuid.uuid4()}@example.com")
    project_id = create_project()
    dataset_version_id = upload_dataset(project_id)
    payload = configuration_payload(dataset_version_id)
    payload["validation_fraction"] = 0.1

    response = client.post(
        f"/api/v1/projects/{project_id}/research-configurations",
        json=payload,
    )

    assert response.status_code == 422
    assert "Both partitions" in response.json()["detail"]
    bundle = client.get(
        f"/api/v1/projects/{project_id}/research-configurations/{dataset_version_id}"
    )
    assert bundle.status_code == 404


def test_requires_explicit_target_selection():
    register_and_login(f"explicit-target-{uuid.uuid4()}@example.com")
    project_id = create_project()
    dataset_version_id = upload_dataset(project_id)
    payload = configuration_payload(dataset_version_id)
    payload["target_column"] = ""

    response = client.post(
        f"/api/v1/projects/{project_id}/research-configurations",
        json=payload,
    )

    assert response.status_code == 422
    bundle = client.get(
        f"/api/v1/projects/{project_id}/research-configurations/{dataset_version_id}"
    )
    assert bundle.status_code == 404
