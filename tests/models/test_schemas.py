"""Tests for Sama-models schemas."""

from __future__ import annotations

import numpy as np
from Sama_models.schemas import (
    Detection,
    Message,
    ResourceBudget,
    ResourceSnapshot,
    TelemetryFrame,
    Track,
)


class TestDetection:
    def test_create(self) -> None:
        det = Detection(
            bbox=(10.0, 20.0, 100.0, 200.0), confidence=0.92, class_name="person", class_id=0
        )
        assert det.class_name == "person"
        assert det.confidence == 0.92

    def test_bbox_tuple(self) -> None:
        det = Detection(bbox=(0.0, 0.0, 50.0, 50.0), confidence=0.5, class_name="car", class_id=1)
        assert len(det.bbox) == 4


class TestTrack:
    def test_create_with_defaults(self) -> None:
        track = Track(
            track_id=1, bbox=(0.0, 0.0, 10.0, 10.0), confidence=0.8, class_name="person", class_id=0
        )
        assert track.age == 0
        assert track.track_id == 1


class TestResourceSnapshot:
    def test_defaults(self) -> None:
        snap = ResourceSnapshot()
        assert snap.cpu_percent == 0.0
        assert snap.battery_percent == 100.0
        assert snap.node_latency_ms == {}


class TestResourceBudget:
    def test_defaults(self) -> None:
        budget = ResourceBudget()
        assert budget.max_memory_mb == 1024.0
        assert budget.max_gflops == 10.0


class TestMessage:
    def test_create_minimal(self) -> None:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        msg = Message(frame=frame, seq=0, drone_id="d1", pipeline_id="p1")
        assert msg.seq == 0
        assert msg.detections == []
        assert msg.frame is not None

    def test_with_detections(self) -> None:
        det = Detection(bbox=(0.0, 0.0, 1.0, 1.0), confidence=0.9, class_name="x", class_id=0)
        msg = Message(seq=1, drone_id="d", pipeline_id="p", detections=[det])
        assert len(msg.detections) == 1


class TestTelemetryFrame:
    def test_create(self) -> None:
        snap = ResourceSnapshot(cpu_percent=40.0)
        tel = TelemetryFrame(drone_id="d1", pipeline_id="p1", seq=100, timestamp=1.0, resource=snap)
        assert tel.detection_count == 0
        assert tel.resource.cpu_percent == 40.0
