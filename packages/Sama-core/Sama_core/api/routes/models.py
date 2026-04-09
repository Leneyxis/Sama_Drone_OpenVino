"""Model registry REST endpoints.

Routes
------
``POST /models/upload``         — Upload XML + BIN; creates a new version.
``GET  /models/latest``         — Manifest for the latest promoted version.
``GET  /models/versions``       — All versions for a task.
``POST /models/promote``        — Promote a version to ``is_latest``.
``GET  /models/{version}/manifest`` — Manifest for a specific version.
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, UploadFile, status
from sqlalchemy.ext.asyncio import AsyncSession

from Sama_core.db import get_db
from Sama_core.model_registry.registry import ModelRegistry
from Sama_core.model_registry.storage import MinIOStorage

router = APIRouter(prefix="/models", tags=["models"])


def _registry(db: AsyncSession) -> ModelRegistry:
    return ModelRegistry(MinIOStorage.from_settings(), db)


@router.post("/upload", status_code=status.HTTP_201_CREATED, summary="Upload a new model version")
async def upload_model(
    db: Annotated[AsyncSession, Depends(get_db)],
    task: str,
    version: str,
    xml_file: UploadFile,
    bin_file: UploadFile,
    notes: str | None = None,
) -> dict[str, Any]:
    """Upload OpenVINO IR XML + BIN and record the version.

    Usage example::

        POST /models/upload?task=person-detection&version=v2
        (multipart: xml_file, bin_file)
    """
    registry = _registry(db)
    xml_bytes = await xml_file.read()
    bin_bytes = await bin_file.read()
    mv = await registry.upload(task, version, xml_bytes, bin_bytes, notes=notes)
    return {"version": mv.version, "task": mv.task, "xml_url": mv.xml_url}


@router.get("/latest", summary="Manifest for the latest promoted model")
async def latest_manifest(
    task: str,
    db: Annotated[AsyncSession, Depends(get_db)],
) -> dict[str, Any]:
    """Return the manifest polled by ModelSyncNode on the edge.

    Usage example::

        GET /models/latest?task=person-detection
    """
    registry = _registry(db)
    manifest = await registry.latest_manifest(task)
    if manifest is None:
        raise HTTPException(status_code=404, detail=f"No promoted version for task {task!r}")
    return manifest


@router.get("/versions", summary="List all versions for a task")
async def list_versions(
    task: str,
    db: Annotated[AsyncSession, Depends(get_db)],
) -> list[dict[str, Any]]:
    """Return all uploaded versions for *task*, newest first.

    Usage example::

        GET /models/versions?task=person-detection
    """
    registry = _registry(db)
    return await registry.list_versions(task)


@router.post("/promote", summary="Promote a version to latest")
async def promote_version(
    task: str,
    version: str,
    db: Annotated[AsyncSession, Depends(get_db)],
) -> dict[str, str]:
    """Mark *version* as the latest for its task.

    Usage example::

        POST /models/promote?task=person-detection&version=v2
    """
    registry = _registry(db)
    try:
        await registry.promote(version)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"promoted": version, "task": task}


@router.get("/{version}/manifest", summary="Manifest for a specific version")
async def version_manifest(
    version: str,
    db: Annotated[AsyncSession, Depends(get_db)],
) -> dict[str, Any]:
    """Return the manifest for *version* regardless of its ``is_latest`` flag.

    Usage example::

        GET /models/v1/manifest
    """
    from sqlalchemy import select  # noqa: PLC0415

    from Sama_core.db.models import ModelVersion  # noqa: PLC0415

    result = await db.execute(
        select(ModelVersion).where(ModelVersion.version == version)
    )
    mv = result.scalar_one_or_none()
    if mv is None:
        raise HTTPException(status_code=404, detail=f"Version {version!r} not found")
    return {
        "version": mv.version,
        "task": mv.task,
        "model_url": mv.xml_url,
        "bin_url": mv.bin_url,
    }
