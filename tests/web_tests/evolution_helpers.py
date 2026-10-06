"""Shared persisted classification setup for evolution integration tests."""
import io
import uuid

from backend.schemas.evolution import EvolutionRunCreate
from backend.services.evolution_runs import create_evolution_run
from test_research_configurations import (
    client,
    configuration_payload,
    create_project,
    register_and_login,
)


def create_balanced_configuration(*, logout=True):
    register_and_login(f"real-evolution-{uuid.uuid4()}@example.com")
    project_id = create_project()
    rows = ["age,income,city,churn"]
    cities = ["Peshawar", "Swat", "Islamabad"]
    for index in range(40):
        label = index % 2
        age = 22 + index // 2 + label * 12
        rows.append(f"{age},{30000 + age * 900},{cities[index % 3]},{label}")
    dataset = client.post(
        f"/api/v1/projects/{project_id}/datasets",
        data={"name": "Balanced Evolution Dataset"},
        files={"file": (
            "evolution.csv",
            io.BytesIO(("\n".join(rows) + "\n").encode()),
            "text/csv",
        )},
    )
    assert dataset.status_code == 201
    version_id = dataset.json()["latest_version"]["id"]
    payload = configuration_payload(version_id)
    payload["validation_fraction"] = 0.25
    response = client.post(
        f"/api/v1/projects/{project_id}/research-configurations", json=payload
    )
    assert response.status_code == 201
    config = response.json()
    if logout:
        client.post("/api/v1/auth/logout")
    return uuid.UUID(project_id), {
        "dataset_version_id": version_id,
        "pipeline_version_id": config["pipeline_version"]["id"],
        "evaluation_protocol_id": config["evaluation_protocol"]["id"],
    }, payload


def create_balanced_run(db, configuration, **controls):
    project_id, references, _ = configuration
    request = EvolutionRunCreate(**references, **{
        "strategy": "mutation_only",
        "offspring_per_parent": 1,
        "survivor_count": 1,
        "max_generations": 2,
        "crossover_per_pair": 0,
        "max_evaluations": 4,
        "timeout_seconds": 20,
        "search_timeout_seconds": 60,
        "random_seed": 42,
        **controls,
    })
    return create_evolution_run(db, project_id=project_id, request=request)
