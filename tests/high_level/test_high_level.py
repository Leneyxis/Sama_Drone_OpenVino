"""Tests for Phase 7: Drone, PipelineBuilder, PipelineConfig, and presets."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from Sama.high_level.builder import PipelineBuilder
from Sama.high_level.config import PipelineConfig
from Sama.high_level.drone import _PRESET_REGISTRY, Drone
from Sama_models.schemas import Detection, Message

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _det(cls: str = "person", conf: float = 0.9) -> Detection:
    return Detection(
        bbox=(10.0, 20.0, 100.0, 200.0),
        confidence=conf,
        class_name=cls,
        class_id=0,
    )


def _msg() -> Message:
    return Message(seq=0, drone_id="d", pipeline_id="p")


# ---------------------------------------------------------------------------
# PipelineConfig
# ---------------------------------------------------------------------------


def test_pipeline_config_defaults() -> None:
    cfg = PipelineConfig()
    assert cfg.max_memory_mb == 2048.0
    assert cfg.max_cpu_percent == 80.0
    assert cfg.confidence == 0.5
    assert cfg.device == "AUTO"
    assert cfg.precision == "INT8"


def test_pipeline_config_custom() -> None:
    cfg = PipelineConfig(max_memory_mb=512, confidence=0.7, device="CPU")
    assert cfg.max_memory_mb == 512
    assert cfg.confidence == 0.7
    assert cfg.device == "CPU"


# ---------------------------------------------------------------------------
# Drone.connect
# ---------------------------------------------------------------------------


def test_drone_connect_int() -> None:
    drone = Drone.connect(0)
    assert drone.uri == 0
    assert drone.fps == 30.0


def test_drone_connect_str() -> None:
    drone = Drone.connect("rtsp://192.168.1.1/stream", fps=15.0)
    assert drone.uri == "rtsp://192.168.1.1/stream"
    assert drone.fps == 15.0


def test_drone_connect_path() -> None:
    drone = Drone.connect("/path/to/clip.mp4")
    assert "/path/to/clip.mp4" in str(drone.uri)


# ---------------------------------------------------------------------------
# Drone.pipeline → PipelineBuilder
# ---------------------------------------------------------------------------


def test_pipeline_returns_builder() -> None:
    drone = Drone.connect(0)
    builder = drone.pipeline("detect-people")
    assert isinstance(builder, PipelineBuilder)


def test_builder_fluent_methods_return_self() -> None:
    drone = Drone.connect(0)
    builder = drone.pipeline("detect-people")
    assert builder.max_memory_mb(512) is builder
    assert builder.max_cpu_percent(70) is builder
    assert builder.confidence(0.6) is builder
    assert builder.device("CPU") is builder
    assert builder.with_model("person-detection") is builder
    assert builder.on_detection(lambda d, m: None) is builder
    assert builder.on_frame(lambda m: None) is builder


def test_builder_unknown_preset_raises() -> None:
    drone = Drone.connect(0)
    with pytest.raises(ValueError, match="Unknown preset"):
        drone.pipeline("no-such-preset").build()


# ---------------------------------------------------------------------------
# Drone.register_preset decorator
# ---------------------------------------------------------------------------


def test_register_preset_callable_via_drone() -> None:
    from Sama.nodes.base import BaseNode  # noqa: PLC0415

    @Drone.register_preset("_test-custom-preset")
    def _custom(cfg: PipelineConfig) -> tuple[list[Any], list[Any]]:
        class _N(BaseNode):
            name = "_test"

            async def process(self, msg: Message) -> Message | None:
                return msg

        return [_N()], []

    assert "_test-custom-preset" in _PRESET_REGISTRY

    drone = Drone.connect(0)
    pipeline = drone.pipeline("_test-custom-preset").build()
    assert pipeline is not None


def test_budget_propagates_to_config() -> None:
    """max_memory_mb set on builder reaches PipelineConfig."""
    drone = Drone.connect(0)
    builder = drone.pipeline("detect-people").max_memory_mb(256)
    assert builder._config.max_memory_mb == 256


# ---------------------------------------------------------------------------
# Built-in presets exist
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("preset", [
    "detect-people",
    "detect-vehicles",
    "detect-faces",
    "track-people",
    "inspect-anomaly",
])
def test_builtin_preset_registered(preset: str) -> None:
    assert preset in _PRESET_REGISTRY


@pytest.mark.parametrize("preset", [
    "detect-people",
    "detect-vehicles",
    "detect-faces",
    "track-people",
    "inspect-anomaly",
])
def test_builtin_preset_returns_nodes_and_middleware(preset: str) -> None:
    cfg = PipelineConfig(camera_source=0)
    nodes, middleware = _PRESET_REGISTRY[preset](cfg)
    assert len(nodes) >= 2  # at least Camera + Infer


# ---------------------------------------------------------------------------
# on_detection callback integration
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_on_detection_callback_called() -> None:
    """on_detection callback receives detections from message."""
    received: list[list[Detection]] = []

    from Sama.high_level.builder import _DetectionCallbackNode  # noqa: PLC0415

    node = _DetectionCallbackNode([lambda dets, msg: received.append(dets)])
    dets = [_det()]
    msg = _msg()
    msg.detections = dets
    result = await node.process(msg)

    assert result is not None
    assert received == [dets]


@pytest.mark.asyncio
async def test_on_frame_callback_called() -> None:
    """on_frame callback receives every message."""
    frames: list[Message] = []

    from Sama.high_level.builder import _FrameCallbackNode  # noqa: PLC0415

    node = _FrameCallbackNode([frames.append])
    msg = _msg()
    result = await node.process(msg)

    assert result is not None
    assert frames == [msg]


# ---------------------------------------------------------------------------
# Pipeline build includes callback nodes
# ---------------------------------------------------------------------------


def test_build_appends_detection_callback_node() -> None:

    drone = Drone.connect(0)
    pipeline = (
        drone.pipeline("detect-people")
        .on_detection(lambda d, m: None)
        .build()
    )
    node_types = [type(n).__name__ for n in pipeline.nodes]
    assert "_DetectionCallbackNode" in node_types


def test_build_appends_frame_callback_node() -> None:

    drone = Drone.connect(0)
    pipeline = (
        drone.pipeline("detect-people")
        .on_frame(lambda m: None)
        .build()
    )
    node_types = [type(n).__name__ for n in pipeline.nodes]
    assert "_FrameCallbackNode" in node_types


# ---------------------------------------------------------------------------
# Full pipeline integration: detect-people on synthetic clip
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_detect_people_preset_runs_on_clip(tmp_path: Path) -> None:
    """Build the detect-people pipeline, inject a mock infer node, run on clip."""
    import cv2  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415

    # Create a short synthetic clip
    clip = tmp_path / "clip.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(clip), fourcc, 10.0, (64, 64))
    for _ in range(5):
        out.write(np.zeros((64, 64, 3), dtype=np.uint8))
    out.release()

    detections_seen: list[int] = []

    drone = Drone.connect(str(clip), fps=100.0)
    builder = (
        drone.pipeline("detect-people")
        .on_detection(lambda dets, msg: detections_seen.append(len(dets)))
    )

    # Patch OVInferNode.setup and OVInferNode.process so we don't need a real model
    from Sama.nodes.infer import OVInferNode  # noqa: PLC0415

    async def _fake_setup(self: object) -> None:
        pass

    async def _fake_process(self: object, msg: Message) -> Message | None:
        if msg.frame is not None:
            msg.detections = [_det()]
        return msg

    with (
        patch.object(OVInferNode, "setup", _fake_setup),
        patch.object(OVInferNode, "process", _fake_process),
    ):
        pipeline = builder.build()
        # Attach camera to pipeline
        for node in pipeline.nodes:
            if hasattr(node, "attach_pipeline"):
                node.attach_pipeline(pipeline)
        await pipeline.run_async()

    # All 5 frames passed through the detection callback
    assert len(detections_seen) == 5
