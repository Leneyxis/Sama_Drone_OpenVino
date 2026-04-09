"""Health-check endpoint."""

from __future__ import annotations

from fastapi import APIRouter

router = APIRouter(tags=["health"])


@router.get("/health", summary="Service health check")
async def health() -> dict[str, str]:
    """Return service health status.

    Usage example::

        GET /health
        → {"status": "ok", "service": "Sama-core"}
    """
    return {"status": "ok", "service": "Sama-core"}
