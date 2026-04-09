"""Fleet status endpoint.

Routes
------
``GET /fleet/status``   — Last-seen state for every known drone.
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from Sama_core.db import get_db
from Sama_core.db.models import Drone

router = APIRouter(prefix="/fleet", tags=["fleet"])


@router.get("/status", summary="Fleet status for all drones")
async def fleet_status(
    db: Annotated[AsyncSession, Depends(get_db)],
) -> list[dict[str, Any]]:
    """Return one entry per known drone with last-seen metadata.

    Usage example::

        GET /fleet/status
        → [{"drone_id": "drone-1", "battery_percent": 75.0, ...}, ...]
    """
    result = await db.execute(
        select(Drone).order_by(Drone.last_seen.desc())
    )
    drones = result.scalars().all()
    return [
        {
            "drone_id": d.drone_id,
            "last_seen": d.last_seen.isoformat() if d.last_seen else None,
            "battery_percent": d.battery_percent,
            "temperature_c": d.temperature_c,
            "cpu_percent": d.cpu_percent,
            "active_model": d.active_model,
        }
        for d in drones
    ]
