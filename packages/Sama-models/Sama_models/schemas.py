"""Shared Pydantic v2 schemas for the Sama drone SDK.

All schemas are pure data — zero logic, zero imports beyond pydantic and numpy.

Usage example::

    from Sama_models.schemas import Message, Detection, ResourceSnapshot
    import numpy as np

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    msg = Message(frame=frame, seq=0, drone_id="drone-1", pipeline_id="pipe-1")
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

# ---------------------------------------------------------------------------
# Detection & Track
# ---------------------------------------------------------------------------

class Detection(BaseModel):
    """A single object detection result from an inference node.

    Usage example::

        det = Detection(
            bbox=(10.0, 20.0, 100.0, 200.0),
            confidence=0.92,
            class_name="person",
            class_id=0,
        )
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    bbox: tuple[float, float, float, float] = Field(
        ...,
        description="Bounding box as (x1, y1, x2, y2) in pixel coordinates.",
    )
    confidence: float = Field(..., ge=0.0, le=1.0)
    class_name: str
    class_id: int


class Track(BaseModel):
    """A tracked object with a stable cross-frame identity.

    Usage example::

        track = Track(
            track_id=42,
            bbox=(10.0, 20.0, 100.0, 200.0),
            confidence=0.88,
            class_name="person",
            class_id=0,
        )
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    track_id: int
    bbox: tuple[float, float, float, float]
    confidence: float = Field(..., ge=0.0, le=1.0)
    class_name: str
    class_id: int
    age: int = Field(default=0, description="Number of frames this track has been alive.")


# ---------------------------------------------------------------------------
# Resource schemas
# ---------------------------------------------------------------------------

class ResourceSnapshot(BaseModel):
    """Point-in-time resource reading collected by ResourceMonitor.

    ResourceSnapshot is a side channel — it is never a Message type in the
    pipeline stream. Middleware receives it via on_resource_update().

    Usage example::

        snap = ResourceSnapshot(
            cpu_percent=45.2,
            memory_used_mb=312.0,
            memory_avail_mb=1200.0,
        )
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    cpu_percent: float = 0.0
    memory_used_mb: float = 0.0
    memory_avail_mb: float = 0.0
    temperature_c: float = 0.0
    battery_percent: float = 100.0
    timestamp: float = 0.0

    # Per-node latency stats (populated by ResourceMonitor.record)
    node_latency_ms: dict[str, float] = Field(default_factory=dict)


class ResourceBudget(BaseModel):
    """Declared hardware budget for a pipeline or inference node.

    Used by OMZResolver to pick the best model that fits the budget.

    Usage example::

        budget = ResourceBudget(max_memory_mb=512, max_gflops=2.0, max_cpu_percent=60.0)
    """

    max_memory_mb: float = Field(default=1024.0, gt=0)
    max_gflops: float = Field(default=10.0, gt=0)
    max_cpu_percent: float = Field(default=80.0, gt=0, le=100)


# ---------------------------------------------------------------------------
# Message – the unit of data flowing through a Pipeline
# ---------------------------------------------------------------------------

class Message(BaseModel):
    """The data envelope passed between nodes in a Pipeline.

    Every field beyond ``frame``, ``seq``, ``drone_id``, and ``pipeline_id``
    is optional — nodes only populate what they produce.

    Usage example::

        import numpy as np
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        msg = Message(frame=frame, seq=0, drone_id="drone-1", pipeline_id="pipe-1")
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    # Core identity
    seq: int = Field(..., description="Monotonically increasing frame sequence number.")
    drone_id: str
    pipeline_id: str
    timestamp: float = Field(default=0.0, description="Frame capture timestamp (epoch seconds).")

    # Frame data — always np.ndarray (H, W, C) BGR
    frame: Any = Field(default=None, description="numpy ndarray (H,W,C) BGR.")

    # Populated by downstream nodes
    detections: list[Detection] = Field(default_factory=list)
    tracks: list[Track] = Field(default_factory=list)
    depth_map: Any = Field(default=None, description="numpy ndarray depth map, same HxW as frame.")

    # Arbitrary metadata passthrough
    meta: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Telemetry
# ---------------------------------------------------------------------------

class TelemetryFrame(BaseModel):
    """A telemetry snapshot published by MQTTNode to the ground station.

    Usage example::

        from Sama_models.schemas import TelemetryFrame, ResourceSnapshot
        snap = ResourceSnapshot(cpu_percent=40.0, memory_used_mb=200.0)
        tel = TelemetryFrame(
            drone_id="drone-1",
            pipeline_id="pipe-1",
            seq=100,
            timestamp=1700000000.0,
            resource=snap,
            detection_count=3,
        )
    """

    drone_id: str
    pipeline_id: str
    seq: int
    timestamp: float
    resource: ResourceSnapshot = Field(default_factory=ResourceSnapshot)
    detection_count: int = 0
    track_count: int = 0
