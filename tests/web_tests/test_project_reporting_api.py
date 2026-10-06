import uuid
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import event

from backend.core.config import settings
from backend.core.security import create_access_token
from backend.database.dependencies import get_db
from backend.main import app
from backend.models import EvolutionRun, Experiment, Project, User
from backend.schemas.project_reporting import ProjectReport
from test_project_reporting import activity, reporting
from test_model_registry_persistence import registry_db, registered_model_factory


def url(project_id):
    return f'/api/v1/projects/{project_id}/report'


@pytest.fixture
def client(registry_db, monkeypatch):
    db, refs = registry_db
    def isolated_db():
        yield db
    monkeypatch.setitem(app.dependency_overrides, get_db, isolated_db)
    with TestClient(app) as client:
        client.cookies.set(settings.auth_cookie_name, create_access_token(refs.user_id))
        yield client


@pytest.mark.parametrize("suffix", ["", "/export"])
def test_unauthenticated_is_401(suffix, client, registry_db):
    client.cookies.clear()
    assert client.get(url(registry_db[1].project_id)+suffix).status_code == 401


@pytest.mark.parametrize("suffix", ["", "/export"])
def test_owned_empty_project_returns_valid_zero_report(suffix, client, registry_db):
    db, refs = registry_db
    project=Project(owner_id=refs.user_id,name='Empty API report');db.add(project);db.flush()
    response=client.get(url(project.id)+suffix)
    assert response.status_code == 200
    result=ProjectReport.model_validate(response.json())
    assert result.project_id == project.id
    assert result.datasets.dataset_count == result.datasets.dataset_version_count == 0
    assert result.experiments.total == result.evolution.total == result.models.total == 0
    assert result.evolution.best_validation_f1_macro is None
    assert result.recent_experiments == result.recent_evolution_runs == result.recent_models == []


@pytest.mark.parametrize("suffix", ["", "/export"])
def test_foreign_and_missing_project_are_404_before_projection(suffix, client, registry_db, monkeypatch):
    from backend.api.routes import reporting as route
    db, _ = registry_db
    user=User(email=f'report-foreign-{uuid.uuid4()}@example.com',password_hash='fixture-only')
    db.add(user);db.flush()
    project=Project(owner_id=user.id,name='Foreign API report');db.add(project);db.flush()
    def forbidden(*args, **kwargs):
        pytest.fail('Projection called before project ownership was verified')
    monkeypatch.setattr(route,'build_project_report',forbidden)
    for project_id in [project.id,uuid.uuid4()]:
        response=client.get(url(project_id)+suffix)
        assert response.status_code == 404
        assert response.json() == {'detail':'Project not found.'}


def test_counts_recent_limits_and_separate_evidence_match_persisted_state(
    client, reporting, registered_model_factory,
):
    db, refs, _ = reporting
    now=datetime.now(timezone.utc)
    statuses=['queued','running','completed','failed','completed','completed','completed']
    for i,status in enumerate(statuses):
        activity(reporting,Experiment,status=status,created_at=now+timedelta(seconds=i))
        # The factory creates this run; populate its persisted progress summary.
        entry=registered_model_factory(status='retired' if i==6 else 'registered',
            retired_at=now if i==6 else None,created_at=now+timedelta(seconds=i))
        run=db.get(EvolutionRun,entry.evolution_run_id)
        run.status=status;run.best_f1_macro=.80 if status=='completed' else .99
        run.best_pipeline_id=entry.pipeline_id
        run.completed_generations=2;run.total_evaluations=4
        run.created_at=now+timedelta(seconds=i)
        db.add(entry);db.flush()
    response=client.get(url(refs.project_id))
    assert response.status_code == 200
    payload=response.json();result=ProjectReport.model_validate(payload)
    assert result.datasets.model_dump() == dict(dataset_count=1,dataset_version_count=1)
    assert result.experiments.model_dump() == dict(total=7,queued=1,running=1,completed=4,failed=1)
    assert result.evolution.total == 7
    assert [getattr(result.evolution,s) for s in ['queued','running','completed','failed']] == [1,1,4,1]
    assert result.evolution.best_validation_f1_macro == .80
    assert 'best_validation_f1_macro' in payload['evolution']
    assert 'best_metric' not in payload['evolution']
    assert result.models.total == 7 and result.models.registered == 6 and result.models.retired == 1
    for recent in [result.recent_experiments,result.recent_evolution_runs,result.recent_models]:
        assert len(recent) == 5
        assert [r.created_at for r in recent] == sorted([r.created_at for r in recent],reverse=True)
    retired=result.recent_models[0]
    assert retired.status == 'retired' and retired.retired_at == now
    assert retired.validation_metrics == {'accuracy':.80,'f1_macro':.79}
    assert retired.final_test_metrics == {'accuracy':.78,'f1_macro':.77}
    assert result.models.latest_registered_model_id == retired.id
    assert set(payload)=={'schema_version','project_id','project_name','project_status','generated_at',
        'datasets','experiments','evolution','models','recent_experiments','recent_evolution_runs','recent_models','limitations'}


@pytest.mark.parametrize("suffix", ["", "/export"])
def test_repeated_gets_execute_no_database_writes(suffix, client, registry_db, monkeypatch):
    db, refs=registry_db
    statements=[]
    def capture(conn,cursor,statement,parameters,context,executemany): statements.append(statement)
    def forbidden(*args, **kwargs): raise AssertionError('GET attempted a database write')
    monkeypatch.setattr(db,'commit',forbidden)
    monkeypatch.setattr(db,'flush',forbidden)
    connection=db.connection();event.listen(connection,'before_cursor_execute',capture)
    try:
        first=client.get(url(refs.project_id)+suffix);second=client.get(url(refs.project_id)+suffix)
        assert first.status_code == second.status_code == 200
        a,b=first.json(),second.json();a.pop('generated_at');b.pop('generated_at')
        assert a==b
        assert statements and all(s.lstrip().upper().startswith('SELECT') for s in statements)
        assert not db.new and not db.dirty and not db.deleted
    finally:
        event.remove(connection,'before_cursor_execute',capture)


def test_export_is_exact_contract_snapshot_with_safe_headers(client, reporting, registered_model_factory):
    db, refs, project=reporting
    project.name='Unicode project — محفوظ';db.flush()
    entry=registered_model_factory(status='retired',retired_at=datetime.now(timezone.utc))
    db.add(entry);db.flush()
    normal=client.get(url(refs.project_id));exported=client.get(url(refs.project_id)+'/export')
    assert exported.status_code == 200
    assert exported.headers['content-type'].startswith('application/json')
    assert exported.headers['content-disposition'] == f'attachment; filename="evomind-project-{refs.project_id}-report.json"'
    assert exported.headers['cache-control'] == 'no-store'
    body=exported.json();ProjectReport.model_validate(body)
    expected=normal.json();body.pop('generated_at');expected.pop('generated_at')
    assert body==expected
    model=body['recent_models'][0]
    assert model['validation_metrics']==entry.validation_metrics
    assert model['final_test_metrics']==entry.final_test_metrics
    assert model['validation_metrics'] != model['final_test_metrics']
    assert model['status']=='retired' and body['models']['retired']==1
    assert body['limitations']
    assert 'محفوظ' in exported.text
    # The recursive field allowlist prevents adding paths, worker/provider state,
    # raw artifacts, secrets, or study telemetry to this product snapshot.
    allowed=set(ProjectReport.model_fields)
    allowed.update({'dataset_count','dataset_version_count','total','queued','running','completed','failed',
        'best_validation_f1_macro','best_pipeline_id','best_evolution_run_id','registered','retired',
        'latest_model_id','latest_registered_model_id','id','status','dataset_version_id','created_at',
        'finished_at','completed_generations','total_evaluations','best_f1_macro','model_id','evolution_run_id',
        'validation_metrics','final_test_metrics','retired_at','accuracy','f1_macro'})
    def check(value):
        if isinstance(value,dict):
            assert set(value)<=allowed
            for child in value.values(): check(child)
        elif isinstance(value,list):
            for child in value: check(child)
    check(body)
    assert 'fixture-only.csv' not in exported.text
    assert 'fixture-only' not in exported.text
