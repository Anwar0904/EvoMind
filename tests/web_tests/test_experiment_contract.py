import uuid

from backend.core.validation import validate_experiment_request
from backend.integrations.experiment_request import (
    build_research_experiment_request,
)
from backend.models.experiment import Experiment


def test_persisted_experiment_builds_valid_research_request():
    experiment = Experiment(
        id=uuid.uuid4(),
        project_id=uuid.uuid4(),
        dataset_version_id=uuid.uuid4(),
        run_id=uuid.uuid4(),
        pipeline_version_id=uuid.uuid4(),
        evaluation_protocol_id=uuid.uuid4(),
        schema_version="1.0",
        random_seed=4_294_967_295,
        resource_limits={
            "timeout_seconds": 300,
            "memory_limit_mb": 1024,
            "cpu_threads": 2,
        },
        parent_experiment_ids=[],
        generation=0,
        retry_of_experiment_id=None,
        status="queued",
    )

    payload = build_research_experiment_request(
        experiment
    )

    assert payload["experiment_id"] == str(
        experiment.id
    )
    assert payload["project_id"] == str(
        experiment.project_id
    )
    assert payload["dataset_version_id"] == str(
        experiment.dataset_version_id
    )

    assert payload["random_seed"] == 4_294_967_295

    assert validate_experiment_request(payload) == []

    assert "status" not in payload
    assert "created_at" not in payload
    assert "started_at" not in payload
    assert "finished_at" not in payload
