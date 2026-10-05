from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    database_url: str

    jwt_secret_key: str
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 60

    dataset_storage_path: str = "datasets/uploads"
    max_dataset_upload_mb: int = 25

    experiment_result_storage_path: str = "experiments/results"

    experiment_worker_poll_interval_seconds: float = 2.0
    experiment_worker_stale_after_seconds: int = 600

    auth_cookie_name: str = "evomind_access_token"
    cookie_secure: bool = False

    frontend_origin: str = "http://localhost:3000"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
