"""Telemetry REST endpoints.

Routes
------
``GET /telemetry/{drone_id}``   — Recent telemetry frames for a drone.
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from Sama_core.db import get_db
from Sama_core.db.models import TelemetryRecord

router = APIRouter(prefix="/telemetry", tags=["telemetry"])


@router.get("/{drone_id}", summary="Recent telemetry for a drone")
async def get_telemetry(
    drone_id: str,
    db: Annotated[AsyncSession, Depends(get_db)],
    limit: Annotated[int, Query(ge=1, le=10_000)] = 100,
) -> list[dict[str, Any]]:
    """Return the most recent *limit* telemetry frames for *drone_id*.

    Usage example::

        GET /telemetry/drone-1?limit=50
    """
    result = await db.execute(
        select(TelemetryRecord)
        .where(TelemetryRecord.drone_id == drone_id)
        .order_by(TelemetryRecord.received_at.desc())
        .limit(limit)
    )
    rows = result.scalars().all()
    return [
        {
            "seq": r.seq,
            "timestamp": r.timestamp,
            "detection_count": r.detection_count,
            "track_count": r.track_count,
            "cpu_percent": r.cpu_percent,
            "memory_used_mb": r.memory_used_mb,
            "temperature_c": r.temperature_c,
            "battery_percent": r.battery_percent,
            "received_at": r.received_at.isoformat() if r.received_at else None,
        }
        for r in rows
    ]
