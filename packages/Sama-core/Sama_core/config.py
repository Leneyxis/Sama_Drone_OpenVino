"""Ground-station configuration (loaded from environment / .env)."""

from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All runtime configuration for the Sama-core ground station.

    Values are read from environment variables or a ``.env`` file in the
    working directory.  Prefix every variable with the class name to avoid
    collisions (``DATABASE_URL``, ``MINIO_ENDPOINT``, …).

    Usage example::

        from Sama_core.config import settings
        print(settings.database_url)
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # -- database -----------------------------------------------------------
    database_url: str = Field(
        "postgresql+asyncpg://sama:sama@localhost:5432/sama",
        description="Async SQLAlchemy connection string",
    )

    # -- MinIO / S3 ---------------------------------------------------------
    minio_endpoint: str = Field("localhost:9000", description="MinIO host:port")
    minio_access_key: str = Field("minioadmin", description="MinIO access key")
    minio_secret_key: str = Field("minioadmin", description="MinIO secret key")
    minio_bucket: str = Field("sama-models", description="Bucket for IR files")
    minio_secure: bool = Field(False, description="Use TLS for MinIO")

    # -- MQTT ---------------------------------------------------------------
    mqtt_broker: str = Field("localhost", description="MQTT broker hostname")
    mqtt_port: int = Field(1883, description="MQTT broker port")
    mqtt_telemetry_topic: str = Field(
        "sama/+/telemetry", description="Wildcard topic for drone telemetry"
    )

    # -- API ----------------------------------------------------------------
    api_host: str = Field("0.0.0.0", description="Uvicorn bind host")
    api_port: int = Field(8000, description="Uvicorn bind port")
    api_debug: bool = Field(False, description="Enable FastAPI debug mode")
    api_cors_origins: list[str] = Field(
        default_factory=list, description="Allowed CORS origins"
    )


settings = Settings()
