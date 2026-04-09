"""Integration tests for the Sama-core REST API.

Uses HTTPX + in-memory SQLite (via async aiosqlite) so the tests run without
a real PostgreSQL or MinIO instance.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

pytest.importorskip("fastapi", reason="fastapi not installed")
pytest.importorskip("httpx", reason="httpx not installed")
pytest.importorskip("aiosqlite", reason="aiosqlite not installed")


# ---------------------------------------------------------------------------
# Fixtures: in-memory SQLite app override
# ---------------------------------------------------------------------------


@pytest.fixture()
async def app_client():
    """Yield an AsyncClient wired to an in-memory SQLite test database."""
    from Sama_core.api.main import create_app  # noqa: PLC0415
    from Sama_core.db.models import Base  # noqa: PLC0415

    # Build an in-memory SQLite engine for tests
    engine = create_async_engine("sqlite+aiosqlite:///:memory:", echo=False)
    TestSession = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    # Override the DB dependency
    from Sama_core.db import get_db  # noqa: PLC0415

    async def _override_db():
        async with TestSession() as session:
            yield session

    app = create_app()
    app.dependency_overrides[get_db] = _override_db

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        yield client

    await engine.dispose()


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_health(app_client: AsyncClient) -> None:
    resp = await app_client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


# ---------------------------------------------------------------------------
# Fleet status (empty)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_fleet_status_empty(app_client: AsyncClient) -> None:
    resp = await app_client.get("/fleet/status")
    assert resp.status_code == 200
    assert resp.json() == []


# ---------------------------------------------------------------------------
# Models — upload → promote → latest manifest
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_model_upload_and_promote(app_client: AsyncClient) -> None:
    """Upload a model version, promote it, then verify latest manifest."""
    # Mock MinIOStorage so no real S3 call is made
    mock_storage = AsyncMock()
    mock_storage.upload = AsyncMock(side_effect=["http://xml-url", "http://bin-url"])

    with patch("Sama_core.api.routes.models.MinIOStorage.from_settings", return_value=mock_storage):
        # Upload
        resp = await app_client.post(
            "/models/upload",
            params={"task": "person-detection", "version": "v1"},
            files={
                "xml_file": ("model.xml", b"<net/>", "text/xml"),
                "bin_file": ("model.bin", b"\x00\x01", "application/octet-stream"),
            },
        )
        assert resp.status_code == 201, resp.text
        data = resp.json()
        assert data["version"] == "v1"
        assert data["task"] == "person-detection"

        # Latest should 404 before promotion
        resp = await app_client.get("/models/latest", params={"task": "person-detection"})
        assert resp.status_code == 404

        # Promote
        resp = await app_client.post(
            "/models/promote", params={"task": "person-detection", "version": "v1"}
        )
        assert resp.status_code == 200

        # Latest now returns manifest
        resp = await app_client.get("/models/latest", params={"task": "person-detection"})
        assert resp.status_code == 200
        manifest = resp.json()
        assert manifest["version"] == "v1"
        assert "model_url" in manifest


@pytest.mark.asyncio
async def test_models_list_versions(app_client: AsyncClient) -> None:
    """list_versions returns an empty list when no models are uploaded."""
    resp = await app_client.get("/models/versions", params={"task": "person-detection"})
    assert resp.status_code == 200
    assert resp.json() == []


@pytest.mark.asyncio
async def test_promote_unknown_version_404(app_client: AsyncClient) -> None:
    with patch("Sama_core.api.routes.models.MinIOStorage.from_settings", return_value=AsyncMock()):
        resp = await app_client.post(
            "/models/promote",
            params={"task": "person-detection", "version": "no-such-version"},
        )
        assert resp.status_code == 404


# ---------------------------------------------------------------------------
# Telemetry
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_telemetry_empty(app_client: AsyncClient) -> None:
    resp = await app_client.get("/telemetry/drone-1")
    assert resp.status_code == 200
    assert resp.json() == []


# ---------------------------------------------------------------------------
# ModelRegistry unit tests (no HTTP)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_model_registry_latest_manifest_no_version() -> None:
    """latest_manifest returns None when no version is promoted."""
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine  # noqa: PLC0415

    from Sama_core.db.models import Base  # noqa: PLC0415
    from Sama_core.model_registry.registry import ModelRegistry  # noqa: PLC0415

    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async with session_factory() as db:
        registry = ModelRegistry(MagicMock(), db)
        result = await registry.latest_manifest("person-detection")
        assert result is None

    await engine.dispose()


# ---------------------------------------------------------------------------
# TelemetryIngest unit tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_telemetry_ingest_parse_and_write() -> None:
    """TelemetryIngest._handle persists a TelemetryRecord row."""
    pytest.importorskip("aiosqlite")

    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine  # noqa: PLC0415
    from sqlalchemy import select  # noqa: PLC0415

    from Sama_core.db.models import Base, TelemetryRecord  # noqa: PLC0415
    from Sama_core.telemetry.ingest import TelemetryIngest  # noqa: PLC0415
    from Sama_models.schemas import TelemetryFrame  # noqa: PLC0415

    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    frame = TelemetryFrame(
        drone_id="drone-1",
        pipeline_id="pipe-1",
        seq=5,
        timestamp=1234567890.0,
        detection_count=2,
        track_count=1,
    )
    payload = frame.model_dump_json().encode()

    ingest = TelemetryIngest("localhost", 1883, "sama/+/telemetry")

    with patch("Sama_core.telemetry.ingest.AsyncSessionLocal", session_factory):
        await ingest._handle("sama/drone-1/telemetry", payload)

    async with session_factory() as db:
        result = await db.execute(select(TelemetryRecord))
        records = result.scalars().all()

    assert len(records) == 1
    assert records[0].drone_id == "drone-1"
    assert records[0].seq == 5
    assert records[0].detection_count == 2

    await engine.dispose()
