"""PipelineConfig — centralised knobs for the high-level API.

Passed to preset functions so they can tune nodes and middleware
(e.g. pick the right OMZ model tier, set FilterNode threshold).

Usage example::

    from Sama.high_level.config import PipelineConfig

    cfg = PipelineConfig(max_memory_mb=512, confidence=0.6)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class PipelineConfig:
    """Runtime budget and tuning knobs for a built pipeline.

    All fields have sensible defaults; override via the
    :class:`~Sama.high_level.builder.PipelineBuilder` fluent methods.

    Usage example::

        cfg = PipelineConfig(max_memory_mb=1024, confidence=0.65, device="CPU")
    """

    max_memory_mb: float = 2048.0
    """Maximum RSS memory the pipeline may use (fed into ResourceBudget)."""

    max_cpu_percent: float = 80.0
    """CPU % ceiling; ThrottleMiddleware uses this as the high-water mark."""

    max_gflops: float | None = None
    """Optional GFLOPS cap for OMZ model selection."""

    confidence: float = 0.5
    """Default confidence threshold forwarded to FilterNode."""

    device: str = "AUTO"
    """OpenVINO device string, e.g. ``'CPU'``, ``'GPU'``, ``'AUTO'``."""

    precision: str = "INT8"
    """IR precision for OVInferNode (``'FP16'``, ``'INT8'``)."""

    camera_source: int | str = 0
    """Camera device index, file path, or RTSP URL (set by ``Drone.connect``)."""

    camera_fps: float = 30.0
    """Target frame rate for CameraNode."""

    extra: dict[str, Any] = field(default_factory=dict)
    """Arbitrary preset-specific overrides."""
