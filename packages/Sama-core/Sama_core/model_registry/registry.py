"""ModelRegistry — orchestrates uploads, versioning, and the manifest.

The manifest is what :class:`~Sama.nodes.model_sync.ModelSyncNode` polls on the
edge to detect new model versions and trigger a hot-swap.

Manifest format::

    {
        "version": "20240101-001",
        "task": "person-detection",
        "model_url": "https://minio.../v1/person-detection.xml?...",
        "bin_url":   "https://minio.../v1/person-detection.bin?..."
    }

Usage example::

    registry = ModelRegistry(storage, db_session)
    meta = await registry.upload(
        task="person-detection",
        version="20240101-001",
        xml_bytes=open("model.xml","rb").read(),
        bin_bytes=open("model.bin","rb").read(),
    )
    await registry.promote("20240101-001")
    manifest = await registry.latest_manifest("person-detection")
"""

from __future__ import annotations

from typing import Any

import structlog
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from Sama_core.db.models import ModelVersion
from Sama_core.model_registry.storage import MinIOStorage

logger = structlog.get_logger()


class ModelRegistry:
    """Upload, promote, and query model versions.

    Usage example::

        registry = ModelRegistry(storage, session)
        await registry.upload("person-detection", "v1", xml_bytes, bin_bytes)
        await registry.promote("v1")
        manifest = await registry.latest_manifest("person-detection")
    """

    def __init__(self, storage: MinIOStorage, db: AsyncSession) -> None:
        self._storage = storage
        self._db = db

    async def upload(
        self,
        task: str,
        version: str,
        xml_bytes: bytes,
        bin_bytes: bytes,
        *,
        notes: str | None = None,
    ) -> ModelVersion:
        """Upload XML+BIN to MinIO and record a new version row.

        Usage example::

            mv = await registry.upload("person-detection", "v2", xml, bin)
        """
        xml_key = f"{task}/{version}/model.xml"
        bin_key = f"{task}/{version}/model.bin"

        xml_url = await self._storage.upload(xml_key, xml_bytes)
        bin_url = await self._storage.upload(bin_key, bin_bytes)

        mv = ModelVersion(
            version=version,
            task=task,
            xml_key=xml_key,
            bin_key=bin_key,
            xml_url=xml_url,
            bin_url=bin_url,
            notes=notes,
        )
        self._db.add(mv)
        await self._db.commit()
        await self._db.refresh(mv)
        logger.info("model_uploaded", version=version, task=task)
        return mv

    async def promote(self, version: str) -> None:
        """Mark *version* as ``is_latest=True`` and demote all others.

        Usage example::

            await registry.promote("v2")
        """
        result = await self._db.execute(
            select(ModelVersion).where(ModelVersion.is_latest == True)  # noqa: E712
        )
        for old in result.scalars():
            old.is_latest = False

        result2 = await self._db.execute(
            select(ModelVersion).where(ModelVersion.version == version)
        )
        mv = result2.scalar_one_or_none()
        if mv is None:
            raise ValueError(f"Version {version!r} not found")
        mv.is_latest = True
        await self._db.commit()
        logger.info("model_promoted", version=version)

    async def latest_manifest(self, task: str) -> dict[str, Any] | None:
        """Return the manifest dict for the latest promoted model of *task*.

        Returns ``None`` if no version has been promoted.

        Usage example::

            manifest = await registry.latest_manifest("person-detection")
        """
        result = await self._db.execute(
            select(ModelVersion).where(
                ModelVersion.task == task,
                ModelVersion.is_latest == True,  # noqa: E712
            )
        )
        mv = result.scalar_one_or_none()
        if mv is None:
            return None
        return {
            "version": mv.version,
            "task": mv.task,
            "model_url": mv.xml_url,
            "bin_url": mv.bin_url,
        }

    async def list_versions(self, task: str) -> list[dict[str, Any]]:
        """Return all versions for a task, newest first.

        Usage example::

            versions = await registry.list_versions("person-detection")
        """
        result = await self._db.execute(
            select(ModelVersion)
            .where(ModelVersion.task == task)
            .order_by(ModelVersion.created_at.desc())
        )
        return [
            {
                "version": mv.version,
                "task": mv.task,
                "is_latest": mv.is_latest,
                "created_at": mv.created_at.isoformat() if mv.created_at else None,
                "notes": mv.notes,
            }
            for mv in result.scalars()
        ]
