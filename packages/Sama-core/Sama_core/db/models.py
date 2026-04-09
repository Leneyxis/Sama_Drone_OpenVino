"""SQLAlchemy ORM models for Sama-core.

Tables
------
- ``drones``          — registered drone IDs with last-seen metadata
- ``model_versions``  — IR versions uploaded to the model registry
- ``telemetry``       — per-frame telemetry frames from edge nodes

Usage example::

    from Sama_core.db.models import Base, Drone, ModelVersion, TelemetryRecord
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import Boolean, DateTime, Float, Integer, String, Text, func
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    """Shared declarative base for all ORM models."""


class Drone(Base):
    """One row per drone that has connected to the ground station."""

    __tablename__ = "drones"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    drone_id: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    last_seen: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )
    battery_percent: Mapped[float] = mapped_column(Float, default=100.0)
    temperature_c: Mapped[float] = mapped_column(Float, default=0.0)
    cpu_percent: Mapped[float] = mapped_column(Float, default=0.0)
    active_model: Mapped[str | None] = mapped_column(String(256), nullable=True)


class ModelVersion(Base):
    """One row per model version uploaded to the registry."""

    __tablename__ = "model_versions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    version: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    task: Mapped[str] = mapped_column(String(64), nullable=False)
    xml_key: Mapped[str] = mapped_column(String(512), nullable=False)
    bin_key: Mapped[str] = mapped_column(String(512), nullable=False)
    xml_url: Mapped[str] = mapped_column(Text, nullable=False)
    bin_url: Mapped[str] = mapped_column(Text, nullable=False)
    is_latest: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)


class TelemetryRecord(Base):
    """One row per TelemetryFrame received from the edge."""

    __tablename__ = "telemetry"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    drone_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    pipeline_id: Mapped[str] = mapped_column(String(128), nullable=False)
    seq: Mapped[int] = mapped_column(Integer, nullable=False)
    timestamp: Mapped[float] = mapped_column(Float, nullable=False)
    detection_count: Mapped[int] = mapped_column(Integer, default=0)
    track_count: Mapped[int] = mapped_column(Integer, default=0)
    cpu_percent: Mapped[float] = mapped_column(Float, default=0.0)
    memory_used_mb: Mapped[float] = mapped_column(Float, default=0.0)
    temperature_c: Mapped[float] = mapped_column(Float, default=0.0)
    battery_percent: Mapped[float] = mapped_column(Float, default=100.0)
    received_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
