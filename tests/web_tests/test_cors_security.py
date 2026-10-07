from fastapi.testclient import TestClient

from backend.core.config import settings
from backend.main import app


def test_trusted_preflight_allows_exact_origin_and_credentials():
    with TestClient(app) as client:
        response=client.options('/api/v1/health',headers={'Origin':settings.frontend_origin,
            'Access-Control-Request-Method':'GET'})
    assert response.status_code==200
    assert response.headers['access-control-allow-origin']==settings.frontend_origin
    assert response.headers['access-control-allow-credentials']=='true'
    assert set(response.headers['access-control-allow-methods'].split(', '))=={'GET','POST','PATCH','DELETE','OPTIONS'}


def test_foreign_preflight_has_no_allow_origin():
    with TestClient(app) as client:
        response=client.options('/api/v1/health',headers={'Origin':'https://evil.example',
            'Access-Control-Request-Method':'GET'})
    assert response.status_code==400
    assert 'access-control-allow-origin' not in response.headers


def test_simple_requests_only_grant_trusted_origin():
    with TestClient(app) as client:
        trusted=client.get('/',headers={'Origin':settings.frontend_origin})
        foreign=client.get('/',headers={'Origin':'https://evil.example'})
    assert trusted.headers['access-control-allow-origin']==settings.frontend_origin
    assert trusted.headers['access-control-allow-credentials']=='true'
    assert 'access-control-allow-origin' not in foreign.headers


def test_unlisted_method_is_rejected():
    with TestClient(app) as client:
        response=client.options('/api/v1/health',headers={'Origin':settings.frontend_origin,
            'Access-Control-Request-Method':'PUT'})
    assert response.status_code==400


def test_unused_authorization_header_is_not_granted():
    with TestClient(app) as client:
        response = client.options('/api/v1/auth/login', headers={
            'Origin': settings.frontend_origin,
            'Access-Control-Request-Method': 'POST',
            'Access-Control-Request-Headers': 'Authorization',
        })
    assert response.status_code == 400
