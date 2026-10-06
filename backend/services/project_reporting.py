from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.models.dataset import Dataset
from backend.models.dataset_version import DatasetVersion
from backend.models.evolution_run import EvolutionRun
from backend.models.experiment import Experiment
from backend.models.project import Project
from backend.models.registered_model import RegisteredModel
from backend.schemas.project_reporting import (
    ProjectDatasetSummary,
    ProjectEvolutionSummary,
    ProjectExperimentSummary,
    ProjectModelSummary,
    ProjectRecentEvolutionRun,
    ProjectRecentExperiment,
    ProjectRecentModel,
    ProjectReport,
)


def _status_count(
    db: Session,
    model,
    *,
    project_id: uuid.UUID,
    status: str,
) -> int:
    statement = (
        select(func.count())
        .select_from(model)
        .where(
            model.project_id == project_id,
            model.status == status,
        )
    )

    return int(db.scalar(statement) or 0)


def _dataset_summary(
    db: Session,
    *,
    project_id: uuid.UUID,
) -> ProjectDatasetSummary:
    dataset_count = db.scalar(
        select(func.count())
        .select_from(Dataset)
        .where(Dataset.project_id == project_id)
    )

    version_count = db.scalar(
        select(func.count())
        .select_from(DatasetVersion)
        .join(
            Dataset,
            Dataset.id == DatasetVersion.dataset_id,
        )
        .where(Dataset.project_id == project_id)
    )

    return ProjectDatasetSummary(
        dataset_count=int(dataset_count or 0),
        dataset_version_count=int(version_count or 0),
    )


def _experiment_summary(
    db: Session,
    *,
    project_id: uuid.UUID,
) -> ProjectExperimentSummary:
    total = db.scalar(
        select(func.count())
        .select_from(Experiment)
        .where(Experiment.project_id == project_id)
    )

    return ProjectExperimentSummary(
        total=int(total or 0),
        queued=_status_count(
            db,
            Experiment,
            project_id=project_id,
            status="queued",
        ),
        running=_status_count(
            db,
            Experiment,
            project_id=project_id,
            status="running",
        ),
        completed=_status_count(
            db,
            Experiment,
            project_id=project_id,
            status="completed",
        ),
        failed=_status_count(
            db,
            Experiment,
            project_id=project_id,
            status="failed",
        ),
    )


def _evolution_summary(
    db: Session,
    *,
    project_id: uuid.UUID,
) -> ProjectEvolutionSummary:
    runs = list(
        db.scalars(
            select(EvolutionRun)
            .where(EvolutionRun.project_id == project_id)
            .order_by(EvolutionRun.created_at.desc(), EvolutionRun.id.desc())
        )
    )

    eligible = [
        run
        for run in runs
        if (run.status == "completed" and run.best_f1_macro is not None)
    ]

    best = (
        max(
            eligible,
            key=lambda run: run.best_f1_macro,
        )
        if eligible
        else None
    )

    return ProjectEvolutionSummary(
        total=len(runs),
        queued=sum(run.status == "queued" for run in runs),
        running=sum(run.status == "running" for run in runs),
        completed=sum(run.status == "completed" for run in runs),
        failed=sum(run.status == "failed" for run in runs),
        best_validation_f1_macro=(best.best_f1_macro if best else None),
        best_pipeline_id=(best.best_pipeline_id if best else None),
        best_evolution_run_id=(best.id if best else None),
    )


def _model_summary(
    db: Session,
    *,
    project_id: uuid.UUID,
) -> ProjectModelSummary:
    models = list(
        db.scalars(
            select(RegisteredModel)
            .where(RegisteredModel.project_id == project_id)
            .order_by(RegisteredModel.created_at.desc(), RegisteredModel.id.desc())
        )
    )

    latest = models[0] if models else None

    return ProjectModelSummary(
        total=len(models),
        registered=sum(model.status == "registered" for model in models),
        retired=sum(model.status == "retired" for model in models),
        latest_model_id=(latest.model_id if latest else None),
        latest_registered_model_id=(latest.id if latest else None),
    )


RECENT_REPORT_LIMIT = 5


def _recent_experiments(
    db: Session,
    *,
    project_id: uuid.UUID,
) -> list[ProjectRecentExperiment]:
    rows = db.scalars(
        select(Experiment)
        .where(Experiment.project_id == project_id)
        .order_by(Experiment.created_at.desc(), Experiment.id.desc())
        .limit(RECENT_REPORT_LIMIT)
    )

    return [
        ProjectRecentExperiment(
            id=row.id,
            status=row.status,
            dataset_version_id=(row.dataset_version_id),
            created_at=row.created_at,
            finished_at=row.finished_at,
        )
        for row in rows
    ]


def _recent_evolution_runs(
    db: Session,
    *,
    project_id: uuid.UUID,
) -> list[ProjectRecentEvolutionRun]:
    rows = db.scalars(
        select(EvolutionRun)
        .where(EvolutionRun.project_id == project_id)
        .order_by(EvolutionRun.created_at.desc(), EvolutionRun.id.desc())
        .limit(RECENT_REPORT_LIMIT)
    )

    return [
        ProjectRecentEvolutionRun(
            id=row.id,
            status=row.status,
            dataset_version_id=(row.dataset_version_id),
            completed_generations=(row.completed_generations),
            total_evaluations=(row.total_evaluations),
            best_f1_macro=row.best_f1_macro,
            best_pipeline_id=(row.best_pipeline_id),
            created_at=row.created_at,
            finished_at=row.finished_at,
        )
        for row in rows
    ]


def _recent_models(
    db: Session,
    *,
    project_id: uuid.UUID,
) -> list[ProjectRecentModel]:
    rows = db.scalars(
        select(RegisteredModel)
        .where(RegisteredModel.project_id == project_id)
        .order_by(RegisteredModel.created_at.desc(), RegisteredModel.id.desc())
        .limit(RECENT_REPORT_LIMIT)
    )

    return [
        ProjectRecentModel(
            id=row.id,
            model_id=row.model_id,
            evolution_run_id=(row.evolution_run_id),
            status=row.status,
            validation_metrics=(row.validation_metrics),
            final_test_metrics=(row.final_test_metrics),
            created_at=row.created_at,
            retired_at=row.retired_at,
        )
        for row in rows
    ]


def build_project_report(
    db: Session,
    *,
    project: Project,
) -> ProjectReport:
    # Reporting must not flush unrelated pending caller changes.
    with db.no_autoflush:
        return ProjectReport(
            schema_version="1.0",
            project_id=project.id,
            project_name=project.name,
            project_status=project.status,
            generated_at=datetime.now(timezone.utc),
            datasets=_dataset_summary(
                db,
                project_id=project.id,
            ),
            experiments=_experiment_summary(
                db,
                project_id=project.id,
            ),
            evolution=_evolution_summary(
                db,
                project_id=project.id,
            ),
            models=_model_summary(
                db,
                project_id=project.id,
            ),
            recent_experiments=(
                _recent_experiments(
                    db,
                    project_id=project.id,
                )
            ),
            recent_evolution_runs=(
                _recent_evolution_runs(
                    db,
                    project_id=project.id,
                )
            ),
            recent_models=_recent_models(
                db,
                project_id=project.id,
            ),
            limitations=[
                (
                    "Best evolution metrics are "
                    "development/validation evidence, "
                    "not final held-out performance."
                ),
                (
                    "Registered-model final-test metrics "
                    "represent recorded final evaluations "
                    "and do not establish generalization."
                ),
                (
                    "The project report does not include "
                    "LLM-guidance research-study results."
                ),
            ],
        )
