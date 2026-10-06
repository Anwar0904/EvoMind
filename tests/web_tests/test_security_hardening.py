import uuid
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import jwt
import pytest
from fastapi.testclient import TestClient

from backend.core.config import settings
from backend.core.security import DUMMY_PASSWORD_HASH, decode_access_token, hash_password
from backend.database.dependencies import get_db
from backend.main import app
from backend.models import User
from test_model_registry_persistence import registry_db


@pytest.fixture
def client(registry_db, monkeypatch):
    db, _ = registry_db
    def isolated_db():
        yield db
    monkeypatch.setitem(app.dependency_overrides, get_db, isolated_db)
    with TestClient(app) as client:
        yield client


def assert_no_cache(response):
    assert response.headers['cache-control'] == 'no-store'
    assert response.headers['pragma'] == 'no-cache'


def test_auth_success_headers_and_cookie_policy(client):
    credentials={'email':f'hardening-{uuid.uuid4()}@example.com','password':'StrongPassword123!'}
    registered=client.post('/api/v1/auth/register',json=credentials)
    assert registered.status_code == 201
    assert_no_cache(registered)
    login=client.post('/api/v1/auth/login',json=credentials)
    assert login.status_code == 200
    assert_no_cache(login)
    cookie=login.headers['set-cookie'].lower()
    assert 'httponly' in cookie and 'samesite=lax' in cookie and 'path=/' in cookie
    me=client.get('/api/v1/auth/me')
    assert me.status_code == 200
    assert_no_cache(me)
    logout=client.post('/api/v1/auth/logout')
    assert logout.status_code == 204
    assert_no_cache(logout)
    after=client.get('/api/v1/auth/me')
    assert after.status_code == 401
    assert_no_cache(after)


@pytest.mark.parametrize('path',['/','/api/v1/health','/api/v1/auth/me','/missing-route'])
def test_security_headers_apply_to_api_success_and_errors(client,path):
    response=client.get(path)
    assert response.headers['x-content-type-options']=='nosniff'
    assert response.headers['x-frame-options']=='DENY'
    assert response.headers['referrer-policy']=='no-referrer'
    assert response.headers['permissions-policy']=='camera=(), microphone=(), geolocation=()'


@pytest.mark.parametrize('case',['invalid','expired','missing_sub','missing_iat','missing_exp','wrong_signature','future_iat','invalid_sub'])
def test_rejected_jwt_cannot_authenticate(client,registry_db,case):
    _, refs=registry_db
    now=datetime.now(timezone.utc)
    claims={'sub':str(refs.user_id),'iat':now,'exp':now+timedelta(minutes=5)}
    if case.startswith('missing_'): claims.pop(case.removeprefix('missing_'))
    elif case=='expired': claims.update(iat=now-timedelta(minutes=10),exp=now-timedelta(minutes=5))
    elif case=='future_iat': claims['iat']=now+timedelta(hours=1)
    elif case=='invalid_sub': claims['sub']='not-a-uuid'
    token='invalid-token' if case=='invalid' else jwt.encode(claims,
        'different-secret-key-at-least-32-chars' if case=='wrong_signature' else settings.jwt_secret_key,
        algorithm=settings.jwt_algorithm)
    assert decode_access_token(token) is None
    client.cookies.set(settings.auth_cookie_name,token)
    response=client.get('/api/v1/auth/me')
    assert response.status_code==401
    assert response.json()=={'detail':'Invalid or expired authentication'}
    assert_no_cache(response)


def test_unknown_and_wrong_password_share_public_failure_and_use_dummy_hash(client,registry_db):
    from backend.services import auth
    db, refs=registry_db
    user=db.get(User,refs.user_id);user.password_hash=hash_password('StrongPassword123!');db.flush()
    wrong=client.post('/api/v1/auth/login',json={'email':user.email,'password':'WrongPassword123!'})
    with patch.object(auth,'verify_password',wraps=auth.verify_password) as verification:
        unknown=client.post('/api/v1/auth/login',json={'email':f'unknown-{uuid.uuid4()}@example.com','password':'WrongPassword123!'})
        verification.assert_called_once_with('WrongPassword123!',DUMMY_PASSWORD_HASH)
    assert wrong.status_code==unknown.status_code==401
    assert wrong.json()==unknown.json()=={'detail':'Invalid email or password'}
    assert 'set-cookie' not in wrong.headers and 'set-cookie' not in unknown.headers
    assert_no_cache(wrong);assert_no_cache(unknown)


def test_validation_and_duplicate_registration_errors_are_not_cacheable(client):
    invalid=client.post('/api/v1/auth/login',json={})
    assert invalid.status_code==422
    assert_no_cache(invalid)
    credentials={'email':f'duplicate-{uuid.uuid4()}@example.com','password':'StrongPassword123!'}
    assert client.post('/api/v1/auth/register',json=credentials).status_code==201
    duplicate=client.post('/api/v1/auth/register',json=credentials)
    assert duplicate.status_code==409
    assert_no_cache(duplicate)
