from functools import lru_cache
from typing import Literal
from urllib.parse import urlsplit

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_environment: Literal["development", "test", "production"] = "development"
    database_url: str

    jwt_secret_key: str
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 60

    dataset_storage_path: str = "datasets/uploads"
    max_dataset_upload_mb: int = 25

    experiment_result_storage_path: str = "experiments/results"

    model_artifact_storage_path: str = "artifacts/models"
    final_evaluation_storage_path: str = "artifacts/evaluations/final"
    model_link_storage_path: str = "artifacts/models/links"

    evolution_search_storage_path: str = "artifacts/evolution/searches"
    evolution_checkpoint_storage_path: str = "artifacts/evolution/checkpoints"
    llm_guidance_study_root: str = "artifacts/evaluations/llm_guidance_development_v1"

    experiment_worker_poll_interval_seconds: float = 2.0
    experiment_worker_stale_after_seconds: int = 600

    evolution_worker_poll_interval_seconds: float = 2.0
    evolution_worker_stale_after_seconds: int = 3900

    auth_cookie_name: str = "evomind_access_token"
    cookie_secure: bool = False

    frontend_origin: str = "http://localhost:3000"

    @model_validator(mode="after")
    def validate_security_configuration(self):
        if self.access_token_expire_minutes < 1:
            raise ValueError("ACCESS_TOKEN_EXPIRE_MINUTES must be positive.")
        if self.max_dataset_upload_mb < 1:
            raise ValueError("MAX_DATASET_UPLOAD_MB must be positive.")
        try:
            origin = urlsplit(self.frontend_origin)
            valid_origin = (
                origin.scheme in {"http", "https"}
                and bool(origin.hostname)
                and origin.username is None and origin.password is None
                and not origin.path and not origin.query and not origin.fragment
                and not any(character.isspace() for character in self.frontend_origin)
                and not any(character in self.frontend_origin for character in "*\\?#")
            )
            # Accessing port also validates malformed/out-of-range port values.
            origin.port
        except ValueError:
            valid_origin = False
        if not valid_origin:
            raise ValueError("FRONTEND_ORIGIN must be an HTTP or HTTPS origin without credentials, paths, queries, or fragments.")
        if self.app_environment == "production":
            secret = self.jwt_secret_key.strip()
            if len(secret) < 32 or secret.upper().startswith("CHANGE_ME"):
                raise ValueError("Production JWT_SECRET_KEY must be at least 32 characters and must not use the example value.")
            if not self.cookie_secure:
                raise ValueError("COOKIE_SECURE must be true in production.")
            if origin.scheme != "https":
                raise ValueError("FRONTEND_ORIGIN must use HTTPS in production.")
        return self

    @property
    def cors_origins(self) -> list[str]:
        return [self.frontend_origin]

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
