"""TelemetryIngest — async MQTT subscriber that persists TelemetryFrames.

Subscribes to ``sama/+/telemetry`` (configurable), deserialises each
payload as a :class:`~Sama_models.schemas.TelemetryFrame`, and writes a
:class:`~Sama_core.db.models.TelemetryRecord` to PostgreSQL.

It also upserts :class:`~Sama_core.db.models.Drone` rows with the latest
battery, temperature, and CPU readings, which powers the ``/fleet/status``
endpoint.

Usage example::

    ingest = TelemetryIngest.from_settings()
    await ingest.run()   # blocks, cancel to stop
"""

from __future__ import annotations

import asyncio
import json

import structlog
from sqlalchemy import select

from Sama_core.config import settings
from Sama_core.db import AsyncSessionLocal
from Sama_core.db.models import Drone, TelemetryRecord
from Sama_models.schemas import TelemetryFrame

logger = structlog.get_logger()


class TelemetryIngest:
    """Subscribe to MQTT and write telemetry rows to PostgreSQL.

    Usage example::

        ingest = TelemetryIngest("localhost", 1883, "sama/+/telemetry")
        await ingest.run()
    """

    def __init__(
        self,
        broker: str,
        port: int,
        topic: str,
    ) -> None:
        self._broker = broker
        self._port = port
        self._topic = topic

    @classmethod
    def from_settings(cls) -> TelemetryIngest:
        """Create an instance from the global settings.

        Usage example::

            ingest = TelemetryIngest.from_settings()
        """
        return cls(
            broker=settings.mqtt_broker,
            port=settings.mqtt_port,
            topic=settings.mqtt_telemetry_topic,
        )

    async def run(self) -> None:
        """Connect to the broker and process messages until cancelled.

        Usage example::

            await ingest.run()
        """
        try:
            import aiomqtt  # noqa: PLC0415
        except ImportError as exc:
            raise RuntimeError(
                "TelemetryIngest requires aiomqtt.  "
                "Install with: pip install Sama-core"
            ) from exc

        logger.info(
            "telemetry_ingest_start",
            broker=self._broker,
            topic=self._topic,
        )
        async with aiomqtt.Client(self._broker, port=self._port) as client:
            await client.subscribe(self._topic)
            async for message in client.messages:
                await self._handle(str(message.topic), message.payload)

    async def _handle(self, topic: str, payload: bytes | str) -> None:
        """Deserialise one MQTT message and persist it."""
        try:
            data = json.loads(payload)
            frame = TelemetryFrame.model_validate(data)
        except Exception as exc:
            logger.warning("telemetry_parse_error", topic=topic, exc_info=exc)
            return

        async with AsyncSessionLocal() as db:
            try:
                await self._write_telemetry(db, frame)
                await self._upsert_drone(db, frame)
                await db.commit()
            except Exception as exc:
                logger.error("telemetry_write_error", exc_info=exc)
                await db.rollback()

    @staticmethod
    async def _write_telemetry(db: object, frame: TelemetryFrame) -> None:
        from sqlalchemy.ext.asyncio import AsyncSession  # noqa: PLC0415

        assert isinstance(db, AsyncSession)
        resource = frame.resource
        record = TelemetryRecord(
            drone_id=frame.drone_id,
            pipeline_id=frame.pipeline_id,
            seq=frame.seq,
            timestamp=frame.timestamp,
            detection_count=frame.detection_count,
            track_count=frame.track_count,
            cpu_percent=resource.cpu_percent,
            memory_used_mb=resource.memory_used_mb,
            temperature_c=resource.temperature_c,
            battery_percent=resource.battery_percent,
        )
        db.add(record)

    @staticmethod
    async def _upsert_drone(db: object, frame: TelemetryFrame) -> None:
        from sqlalchemy.dialects.postgresql import insert  # noqa: PLC0415
        from sqlalchemy.ext.asyncio import AsyncSession  # noqa: PLC0415

        assert isinstance(db, AsyncSession)
        resource = frame.resource
        stmt = (
            insert(Drone)
            .values(
                drone_id=frame.drone_id,
                battery_percent=resource.battery_percent,
                temperature_c=resource.temperature_c,
                cpu_percent=resource.cpu_percent,
            )
            .on_conflict_do_update(
                index_elements=["drone_id"],
                set_={
                    "battery_percent": resource.battery_percent,
                    "temperature_c": resource.temperature_c,
                    "cpu_percent": resource.cpu_percent,
                },
            )
        )
        await db.execute(stmt)
