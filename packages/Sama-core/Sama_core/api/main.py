"""Sama-core FastAPI application factory.

Usage example::

    uvicorn Sama_core.api.main:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from Sama_core.api.routes import fleet, health, models, telemetry
from Sama_core.config import settings
from Sama_core.db import engine
from Sama_core.db.models import Base

logger = structlog.get_logger()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Create tables on startup (idempotent; use Alembic for migrations)."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    logger.info("sama_core_started", host=settings.api_host, port=settings.api_port)
    yield
    await engine.dispose()


def create_app() -> FastAPI:
    """Construct and configure the FastAPI application.

    Usage example::

        from Sama_core.api.main import create_app
        app = create_app()
    """
    app = FastAPI(
        title="Sama Ground Station",
        description=(
            "OTA model updates, telemetry persistence, and fleet status "
            "for the Sama drone SDK."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )

    if settings.api_cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.api_cors_origins,
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    app.include_router(health.router)
    app.include_router(models.router)
    app.include_router(telemetry.router)
    app.include_router(fleet.router)

    return app


app = create_app()
