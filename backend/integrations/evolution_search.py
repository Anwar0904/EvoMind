from __future__ import annotations

import uuid
from copy import deepcopy

from sqlalchemy.orm import Session

from backend.core.config import settings
from backend.evolution.checkpoint_storage import (
    LocalCheckpointStore,
)
from backend.evolution.checkpoint_provenance import latest_search_checkpoint
from backend.evolution.checkpoints import (
    build_search_checkpoint,
)
from backend.evolution.lineage import pipeline_id
from backend.evolution.records import (
    build_search_record,
    load_search_record,
    save_search_record,
)
from backend.evolution.search import run_population_search
from backend.evolution.search_space import (
    classification_search_space,
    describe_classification_search_space,
)
from backend.evolution.storage import LocalSearchStore
from backend.integrations.sql_experiment_resolver import (
    SQLExperimentResolver,
)
from backend.models.evolution_run import EvolutionRun
from backend.ml.fingerprints import fingerprint_classification_data


class EvolutionIntegrationError(RuntimeError):
    """Raised when Web/System evolution integration cannot proceed."""


def _search_store() -> LocalSearchStore:
    return LocalSearchStore(
        settings.evolution_search_storage_path,
    )


def _checkpoint_store() -> LocalCheckpointStore:
    return LocalCheckpointStore(
        settings.evolution_checkpoint_storage_path,
    )


def _configuration(
    *,
    run: EvolutionRun,
    numeric_columns: list[str],
    categorical_columns: list[str],
    validation_fraction: float,
    search_space_description: dict,
) -> dict:
    controls = deepcopy(run.configuration)

    return {
        **controls,
        "numeric_columns": list(numeric_columns),
        "categorical_columns": list(categorical_columns),
        "validation_fraction": validation_fraction,
        "random_seed": run.random_seed,
        "search_space": deepcopy(
            search_space_description
        ),
        "llm_enabled": False,
    }


def _sync_checkpoint_progress(
    db: Session,
    *,
    run: EvolutionRun,
    state: dict,
) -> None:
    survivors = state["survivors"]

    if not survivors:
        raise EvolutionIntegrationError(
            "A completed generation has no survivors."
        )

    best = survivors[0]

    run.completed_generations = (
        state["completed_generations"]
    )
    run.total_evaluations = (
        state["total_evaluations"]
    )
    run.best_f1_macro = float(
        best["metrics"]["f1_macro"]
    )
    run.best_pipeline_id = pipeline_id(
        best["pipeline"]
    )

    db.commit()
    db.refresh(run)


def _persist_checkpoint(
    db: Session,
    *,
    run: EvolutionRun,
    state: dict,
    configuration: dict,
    store: LocalCheckpointStore,
) -> None:
    generation = state["completed_generations"]

    try:
        existing = store.load(
            str(run.search_id),
            generation,
        )
    except FileNotFoundError:
        existing = None

    if existing is None:
        checkpoint = build_search_checkpoint(
            state,
            search_id=str(run.search_id),
            dataset_version_id=str(
                run.dataset_version_id
            ),
            evaluation_protocol_id=str(
                run.evaluation_protocol_id
            ),
            configuration=configuration,
        )

        store.save(checkpoint)

    else:
        if existing["state"] != state:
            raise EvolutionIntegrationError(
                "Existing checkpoint differs from "
                "the reproduced generation state."
            )

        if existing["configuration"] != configuration:
            raise EvolutionIntegrationError(
                "Existing checkpoint configuration differs "
                "from the evolution run."
            )

    _sync_checkpoint_progress(
        db,
        run=run,
        state=state,
    )


def _sync_terminal_result(
    db: Session,
    *,
    run: EvolutionRun,
    record: dict,
) -> None:
    result = record["result"]
    survivors = result["survivors"]

    if not survivors:
        raise EvolutionIntegrationError(
            "Terminal evolution result has no survivors."
        )

    best = survivors[0]

    run.completed_generations = len(
        result["history"]
    )
    run.total_evaluations = (
        result["total_evaluations"]
    )
    run.best_f1_macro = float(
        best["metrics"]["f1_macro"]
    )
    run.best_pipeline_id = pipeline_id(
        result["best_pipeline"]
    )
    run.stop_reason = result["stop_reason"]

    db.commit()
    db.refresh(run)


def run_persisted_evolution_search(
    db: Session,
    *,
    evolution_run_id: uuid.UUID,
) -> dict:
    run = db.get(
        EvolutionRun,
        evolution_run_id,
    )

    if run is None:
        raise LookupError(
            "Evolution run not found."
        )

    if run.strategy != "mutation_only":
        raise EvolutionIntegrationError(
            "Unsupported evolution strategy."
        )

    search_store = _search_store()
    checkpoint_store = _checkpoint_store()

    # Idempotency:
    # if the immutable terminal search already exists,
    # never execute the research search again.
    try:
        existing = load_search_record(
            str(run.search_id),
            search_store,
        )
    except FileNotFoundError:
        existing = None

    if existing is not None:
        if (
            existing["dataset_version_id"]
            != str(run.dataset_version_id)
            or existing["evaluation_protocol_id"]
            != str(run.evaluation_protocol_id)
        ):
            raise EvolutionIntegrationError(
                "Stored search identity differs from "
                "the persisted evolution run."
            )

        _sync_terminal_result(
            db,
            run=run,
            record=existing,
        )

        return existing

    resolver = SQLExperimentResolver(
        db,
        project_id=run.project_id,
        dataset_version_id=(
            run.dataset_version_id
        ),
    )

    dataset = resolver.get_dataset(
        str(run.dataset_version_id)
    )

    pipeline = resolver.get_pipeline(
        str(run.pipeline_version_id)
    )

    evaluation = resolver.get_evaluation(
        str(run.evaluation_protocol_id)
    )

    space = classification_search_space(
        pipeline.specification,
        forest_random_state=42,
    )

    space_description = (
        describe_classification_search_space(
            space
        )
    )

    configuration = _configuration(
        run=run,
        numeric_columns=dataset.numeric_columns,
        categorical_columns=(
            dataset.categorical_columns
        ),
        validation_fraction=(
            evaluation.validation_fraction
        ),
        search_space_description=(
            space_description
        ),
    )

    # The research resume contract verifies the exact resolved development data.
    configuration["data_fingerprints"] = {
        "development": fingerprint_classification_data(dataset.X, dataset.y),
    }

    controls = run.configuration

    def on_checkpoint(state: dict) -> None:
        _persist_checkpoint(
            db,
            run=run,
            state=deepcopy(state),
            configuration=configuration,
            store=checkpoint_store,
        )

    try:
        resume_checkpoint = latest_search_checkpoint(
            str(run.search_id), checkpoint_store,
        )
    except FileNotFoundError:
        resume_checkpoint = None

    if resume_checkpoint is not None:
        if (
            resume_checkpoint["dataset_version_id"] != str(run.dataset_version_id)
            or resume_checkpoint["evaluation_protocol_id"]
            != str(run.evaluation_protocol_id)
        ):
            raise EvolutionIntegrationError(
                "Stored checkpoint identity differs from the persisted evolution run."
            )
        if resume_checkpoint["configuration"] != configuration:
            raise EvolutionIntegrationError(
                "Stored checkpoint configuration differs from the evolution run."
            )

    result = run_population_search(
        deepcopy(space["reference_pipelines"]),
        dataset.X,
        dataset.y,
        offspring_per_parent=(
            controls["offspring_per_parent"]
        ),
        survivor_count=(
            controls["survivor_count"]
        ),
        max_generations=(
            controls["max_generations"]
        ),
        numeric_columns=list(
            dataset.numeric_columns
        ),
        categorical_columns=list(
            dataset.categorical_columns
        ),
        validation_fraction=(
            evaluation.validation_fraction
        ),
        random_seed=run.random_seed,
        timeout_seconds=(
            controls["timeout_seconds"]
        ),
        crossover_per_pair=(
            controls["crossover_per_pair"]
        ),
        max_evaluations=(
            controls["max_evaluations"]
        ),
        search_timeout_seconds=(
            controls["search_timeout_seconds"]
        ),
        on_checkpoint=on_checkpoint,
        resume_checkpoint=deepcopy(resume_checkpoint),
        search_space=deepcopy(space),
    )

    record = build_search_record(
        result,
        dataset_version_id=str(
            run.dataset_version_id
        ),
        evaluation_protocol_id=str(
            run.evaluation_protocol_id
        ),
        configuration=configuration,
        search_id=str(run.search_id),
    )

    save_search_record(
        record,
        search_store,
    )

    persisted = load_search_record(
        str(run.search_id),
        search_store,
    )

    if persisted != record:
        raise EvolutionIntegrationError(
            "Saved evolution result changed "
            "during readback."
        )

    _sync_terminal_result(
        db,
        run=run,
        record=persisted,
    )

    return persisted
