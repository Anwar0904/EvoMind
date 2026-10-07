import pytest
from pydantic import ValidationError

from backend.core.config import Settings


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch):
    # _env_file=None disables dotenv, but environment variables still apply.
    for field in Settings.model_fields:
        monkeypatch.delenv(field.upper(),raising=False)
        monkeypatch.delenv(field,raising=False)


def base_settings(**overrides):
    return Settings(_env_file=None,**{'database_url':'postgresql://fixture',
        'jwt_secret_key':'fixture-secret-key',**overrides})


def production(**overrides):
    return base_settings(**{'app_environment':'production','jwt_secret_key':'x'*64,
        'cookie_secure':True,'frontend_origin':'https://app.example.com',
        'trusted_hosts':['api.example.com','api','127.0.0.1'],**overrides})


def test_development_defaults_remain_local_friendly():
    config=base_settings()
    assert config.app_environment=='development'
    assert config.cookie_secure is False
    assert config.frontend_origin=='http://localhost:3000'
    assert config.cors_origins==['http://localhost:3000']


@pytest.mark.parametrize('environment',['development','test'])
def test_nonproduction_allows_local_http_and_insecure_cookie(environment):
    assert base_settings(app_environment=environment,cookie_secure=False,frontend_origin='http://localhost:3000')


def test_unknown_environment_is_rejected():
    with pytest.raises(ValidationError): base_settings(app_environment='staging')


@pytest.mark.parametrize('secret',['','short','x'*31,'CHANGE_ME','CHANGE_ME_TO_A_RANDOM_SECRET_AT_LEAST_32_CHARACTERS',' '*64])
def test_production_rejects_short_or_placeholder_secret(secret):
    with pytest.raises(ValidationError,match='Production JWT_SECRET_KEY'): production(jwt_secret_key=secret)


def test_production_requires_secure_cookies():
    with pytest.raises(ValidationError,match='COOKIE_SECURE'): production(cookie_secure=False)


def test_production_requires_https():
    with pytest.raises(ValidationError,match='HTTPS in production'): production(frontend_origin='http://app.example.com')


def test_valid_production_configuration_is_accepted():
    config=production()
    assert config.cookie_secure and config.cors_origins==['https://app.example.com']


@pytest.mark.parametrize('field',['access_token_expire_minutes','max_dataset_upload_mb'])
@pytest.mark.parametrize('value',[0,-1])
def test_token_and_upload_limits_must_be_positive(field,value):
    with pytest.raises(ValidationError,match='must be positive'): base_settings(**{field:value})


@pytest.mark.parametrize('origin',['*','localhost:3000','ftp://host','https://','http:// bad.example',
    'https://user:password@host','https://host/path','https://host/','https://host?x=1',
    'https://host#fragment','https://host?','https://host#','https://host:invalid',
    'https://host:99999','https://*.example.com','https://host\\path'])
def test_malformed_or_non_origin_urls_are_rejected(origin):
    with pytest.raises(ValidationError,match='FRONTEND_ORIGIN'): base_settings(frontend_origin=origin)


@pytest.mark.parametrize('origin',['http://localhost:3000','http://127.0.0.1:8000','http://[::1]:3000','https://app.example.com:443'])
def test_cors_contains_only_the_configured_origin(origin):
    assert base_settings(frontend_origin=origin).cors_origins==[origin]


def test_database_configuration_is_required():
    with pytest.raises(ValidationError): Settings(_env_file=None,jwt_secret_key='x'*64)


def test_production_requires_explicit_trusted_hosts():
    with pytest.raises(ValidationError, match='TRUSTED_HOSTS'):
        production(trusted_hosts=['testserver'])


@pytest.mark.parametrize('hosts', [[], ['*'], ['*.example.com'], ['https://api.example.com'], ['api.example.com:8000']])
def test_trusted_hosts_reject_wildcards_and_urls(hosts):
    with pytest.raises(ValidationError, match='TRUSTED_HOSTS'):
        base_settings(trusted_hosts=hosts)


@pytest.mark.parametrize('secret', ['evomind-docker-development-secret-change-me-123456789', 'placeholder-secret-key-long-enough-for-32-characters'])
def test_production_rejects_embedded_development_secrets(secret):
    with pytest.raises(ValidationError, match='Production JWT_SECRET_KEY'):
        production(jwt_secret_key=secret)


def test_jwt_algorithm_has_no_fallback():
    with pytest.raises(ValidationError): base_settings(jwt_algorithm='none')


def test_production_database_placeholder_rejected():
    with pytest.raises(ValidationError, match='DATABASE_URL'):
        production(database_url='postgresql://evomind:CHANGE_ME@postgres/evomind')
