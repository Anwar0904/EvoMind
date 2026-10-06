import uuid
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import event

from backend.models import Dataset, DatasetVersion, EvolutionRun, Experiment, Project
from backend.schemas.project_reporting import ProjectReport
from backend.services.project_reporting import build_project_report
from test_model_registry_persistence import registry_db, registered_model_factory


@pytest.fixture
def reporting(registry_db):
    db, refs = registry_db
    project = db.get(Project, refs.project_id)
    return db, refs, project


def report(context):
    db, _, project = context
    return build_project_report(db, project=project)


def activity(context, model, **overrides):
    db, refs, _ = context
    values = dict(project_id=refs.project_id, dataset_version_id=refs.dataset_version_id,
                  pipeline_version_id=refs.pipeline_version_id,
                  evaluation_protocol_id=refs.evaluation_protocol_id, random_seed=42)
    if model is Experiment:
        values.update(run_id=uuid.uuid4(), resource_limits={})
    else:
        values.update(configuration={})
    row = model(**{**values, **overrides})
    db.add(row)
    db.flush()
    return row


def test_empty_project_validates_and_has_null_best_fields(reporting):
    db, refs, _ = reporting
    project = Project(owner_id=refs.user_id, name='Empty reporting fixture')
    db.add(project); db.flush()
    result = build_project_report(db, project=project)
    assert ProjectReport.model_validate(result.model_dump()) == result
    assert result.datasets.model_dump() == dict(dataset_count=0, dataset_version_count=0)
    assert result.experiments.model_dump() == dict(total=0, queued=0, running=0, completed=0, failed=0)
    assert result.evolution.total == result.models.total == 0
    assert result.evolution.best_validation_f1_macro is None
    assert result.evolution.best_pipeline_id is None
    assert result.evolution.best_evolution_run_id is None
    assert result.models.latest_model_id is result.models.latest_registered_model_id is None
    assert result.recent_experiments == result.recent_evolution_runs == result.recent_models == []
    assert result.project_id == project.id and result.project_name == project.name
    assert result.project_status == 'active' and result.schema_version == '1.0'
    assert result.generated_at.utcoffset() == timedelta(0)


def test_dataset_versions_count_through_project_join(reporting):
    db, refs, _ = reporting
    db.add(DatasetVersion(dataset_id=refs.dataset_id, version_number=2, original_filename='v2.csv',
                          stored_path='fixture-v2.csv', sha256='a'*64, size_bytes=10, row_count=2, column_count=2))
    db.add(Dataset(project_id=refs.project_id, name='Unversioned'))
    foreign = Project(owner_id=refs.user_id, name='Other project'); db.add(foreign); db.flush()
    dataset = Dataset(project_id=foreign.id, name='Foreign dataset'); db.add(dataset); db.flush()
    db.add(DatasetVersion(dataset_id=dataset.id, version_number=1, original_filename='foreign.csv',
                          stored_path='foreign.csv', sha256='b'*64, size_bytes=10, row_count=2, column_count=2)); db.flush()
    assert report(reporting).datasets.model_dump() == dict(dataset_count=2, dataset_version_count=2)


@pytest.mark.parametrize('model,section', [(Experiment,'experiments'), (EvolutionRun,'evolution')])
def test_lifecycle_counts_do_not_reclassify_unknown_states(reporting, model, section):
    for status in ['queued','running','completed','failed','internal_other']:
        activity(reporting, model, status=status)
    summary = getattr(report(reporting), section)
    assert summary.total == 5
    assert [getattr(summary,s) for s in ['queued','running','completed','failed']] == [1,1,1,1]


def test_best_is_completed_validation_only(reporting):
    activity(reporting, EvolutionRun, status='running', best_f1_macro=1.0)
    activity(reporting, EvolutionRun, status='failed', best_f1_macro=.99)
    activity(reporting, EvolutionRun, status='completed', best_f1_macro=None)
    activity(reporting, EvolutionRun, status='completed', best_f1_macro=.60)
    winner = activity(reporting, EvolutionRun, status='completed', best_f1_macro=.80, best_pipeline_id='a'*64)
    result = report(reporting).evolution
    assert result.best_validation_f1_macro == .80
    assert result.best_pipeline_id == winner.best_pipeline_id
    assert result.best_evolution_run_id == winner.id


def test_no_completed_scored_winner_keeps_best_null(reporting):
    activity(reporting, EvolutionRun, status='running', best_f1_macro=.9)
    activity(reporting, EvolutionRun, status='failed', best_f1_macro=.95)
    activity(reporting, EvolutionRun, status='completed')
    result = report(reporting).evolution
    assert result.best_validation_f1_macro is None
    assert result.best_pipeline_id is None and result.best_evolution_run_id is None


@pytest.mark.parametrize('model,section', [(Experiment,'recent_experiments'), (EvolutionRun,'recent_evolution_runs')])
def test_recent_activity_is_limited_and_newest_first(reporting, model, section):
    now = datetime.now(timezone.utc)
    rows = [activity(reporting, model, created_at=now+timedelta(seconds=i)) for i in range(7)]
    recent = getattr(report(reporting), section)
    assert len(recent) == 5
    assert [r.id for r in recent] == [r.id for r in reversed(rows[2:])]
    assert all(r.dataset_version_id == reporting[1].dataset_version_id for r in recent)


def test_models_retain_retirement_metrics_and_latest_identity(reporting, registered_model_factory):
    db, _, _ = reporting
    now = datetime.now(timezone.utc)
    rows=[]
    for i in range(7):
        row=registered_model_factory(created_at=now+timedelta(seconds=i),
            status='retired' if i%2==0 else 'registered', retired_at=now if i%2==0 else None)
        db.add(row); db.flush(); rows.append(row)
    result=report(reporting)
    assert result.models.total == 7 and result.models.registered == 3 and result.models.retired == 4
    assert result.models.latest_model_id == rows[-1].model_id
    assert result.models.latest_registered_model_id == rows[-1].id
    assert [r.id for r in result.recent_models] == [r.id for r in reversed(rows[2:])]
    recent=result.recent_models[0]
    assert recent.status == 'retired' and recent.retired_at == now
    assert recent.validation_metrics == rows[-1].validation_metrics
    assert recent.final_test_metrics == rows[-1].final_test_metrics
    assert recent.validation_metrics != recent.final_test_metrics


def test_other_project_activity_is_excluded(reporting, registered_model_factory):
    db, refs, _ = reporting
    foreign=Project(owner_id=refs.user_id,name='Other reporting project');db.add(foreign);db.flush()
    activity(reporting, Experiment, project_id=foreign.id)
    activity(reporting, EvolutionRun, project_id=foreign.id,status='completed',best_f1_macro=1.0)
    row=registered_model_factory(project_id=foreign.id);db.add(row);db.flush()
    result=report(reporting)
    assert result.experiments.total == result.models.total == 0
    assert result.recent_experiments == result.recent_models == []
    assert result.evolution.best_evolution_run_id is None
    assert result.evolution.total == 1
    assert [r.id for r in result.recent_evolution_runs] == [row.evolution_run_id]


def test_projection_emits_only_selects_without_flush_commit_or_research_fields(reporting, monkeypatch):
    db, _, project=reporting
    statements=[]
    def capture(conn,cursor,statement,parameters,context,executemany): statements.append(statement)
    def forbidden(*args, **kwargs): raise AssertionError('Reporting attempted a write')
    # Even with autoflush enabled and pending changes, projection must not write.
    db.autoflush=True
    pending=Dataset(project_id=project.id,name='Pending caller change');db.add(pending)
    monkeypatch.setattr(db,'flush',forbidden)
    monkeypatch.setattr(db,'commit',forbidden)
    connection=db.connection();event.listen(connection,'before_cursor_execute',capture)
    try:
        result=report(reporting)
        assert statements and all(s.lstrip().upper().startswith('SELECT') for s in statements)
        assert pending in db.new and result.datasets.dataset_count == 1
        payload=result.model_dump()
        assert set(payload)=={'schema_version','project_id','project_name','project_status','generated_at',
            'datasets','experiments','evolution','models','recent_experiments','recent_evolution_runs','recent_models','limitations'}
        assert 'development/validation' in result.limitations[0]
        assert 'do not establish generalization' in result.limitations[1]
        assert 'does not include LLM-guidance research-study' in result.limitations[2]
    finally:
        event.remove(connection,'before_cursor_execute',capture)


@pytest.mark.parametrize('model,section', [(Experiment,'recent_experiments'), (EvolutionRun,'recent_evolution_runs')])
def test_timestamp_ties_have_stable_identity_order(reporting, model, section):
    now=datetime.now(timezone.utc)
    rows=[activity(reporting,model,created_at=now,id=uuid.UUID(int=i)) for i in range(1,7)]
    result=getattr(report(reporting),section)
    assert [r.id for r in result] == [r.id for r in reversed(rows[1:])]
