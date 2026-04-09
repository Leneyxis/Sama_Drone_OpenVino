"""Tests for Phase 5 perception nodes: Camera, Tracker, Filter, Depth, Record."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from Sama.nodes.filter import FilterNode
from Sama.nodes.tracker import TrackerNode, _iou
from Sama_models.schemas import Detection, Message

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

cv2 = pytest.importorskip("cv2", reason="opencv-python not installed")


def _make_msg(seq: int = 0, detections: list[Detection] | None = None) -> Message:
    return Message(
        seq=seq,
        drone_id="d",
        pipeline_id="p",
        detections=detections or [],
    )


def _det(
    x1: float = 10.0,
    y1: float = 20.0,
    x2: float = 100.0,
    y2: float = 200.0,
    cls: str = "person",
    conf: float = 0.9,
) -> Detection:
    return Detection(bbox=(x1, y1, x2, y2), confidence=conf, class_name=cls, class_id=0)


def _make_video(path: Path, num_frames: int = 30, size: tuple[int, int] = (64, 64)) -> Path:
    """Write a synthetic mp4 clip for testing (returns the path)."""
    import cv2

    w, h = size
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(path), fourcc, 10.0, (w, h))
    for i in range(num_frames):
        frame = np.full((h, w, 3), (i * 8 % 256, 100, 200), dtype=np.uint8)
        out.write(frame)
    out.release()
    return path


# ---------------------------------------------------------------------------
# _iou helper
# ---------------------------------------------------------------------------


def test_iou_perfect_overlap() -> None:
    box = (0.0, 0.0, 10.0, 10.0)
    assert _iou(box, box) == pytest.approx(1.0)


def test_iou_no_overlap() -> None:
    a = (0.0, 0.0, 5.0, 5.0)
    b = (10.0, 10.0, 20.0, 20.0)
    assert _iou(a, b) == pytest.approx(0.0)


def test_iou_partial_overlap() -> None:
    a = (0.0, 0.0, 10.0, 10.0)
    b = (5.0, 5.0, 15.0, 15.0)
    # intersection = 5x5=25, union = 100+100-25=175
    assert _iou(a, b) == pytest.approx(25 / 175, abs=1e-5)


# ---------------------------------------------------------------------------
# TrackerNode
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_tracker_assigns_ids_on_first_frame() -> None:
    tracker = TrackerNode()
    msg = _make_msg(detections=[_det(), _det(x1=200.0, y1=300.0, x2=300.0, y2=400.0)])
    result = await tracker.process(msg)
    assert result is not None
    assert len(result.tracks) == 2
    ids = {t.track_id for t in result.tracks}
    assert len(ids) == 2  # unique IDs


@pytest.mark.asyncio
async def test_tracker_stable_ids_across_frames() -> None:
    """Same detection in two consecutive frames should keep the same track ID."""
    tracker = TrackerNode(min_iou=0.1)
    det = _det()

    msg1 = _make_msg(seq=0, detections=[det])
    res1 = await tracker.process(msg1)
    assert res1 is not None
    original_id = res1.tracks[0].track_id

    # Slightly shifted detection (should still match via IoU)
    msg2 = _make_msg(seq=1, detections=[_det(x1=11.0, y1=21.0, x2=101.0, y2=201.0)])
    res2 = await tracker.process(msg2)
    assert res2 is not None
    assert res2.tracks[0].track_id == original_id


@pytest.mark.asyncio
async def test_tracker_stable_ids_over_30_frames() -> None:
    """Track ID for a stationary object must not change over 30 frames."""
    tracker = TrackerNode(min_iou=0.1)
    det = _det()
    first_id: int | None = None

    for i in range(30):
        msg = _make_msg(seq=i, detections=[det])
        result = await tracker.process(msg)
        assert result is not None
        assert len(result.tracks) == 1
        if first_id is None:
            first_id = result.tracks[0].track_id
        else:
            assert result.tracks[0].track_id == first_id


@pytest.mark.asyncio
async def test_tracker_removes_stale_tracks() -> None:
    """Tracks not matched for max_lost+1 frames should disappear."""
    tracker = TrackerNode(max_lost=2)
    msg1 = _make_msg(detections=[_det()])
    await tracker.process(msg1)

    for i in range(4):
        msg = _make_msg(seq=i + 1, detections=[])
        result = await tracker.process(msg)

    assert result is not None
    assert len(result.tracks) == 0


@pytest.mark.asyncio
async def test_tracker_increments_age() -> None:
    """Track age should increment with each matched frame."""
    tracker = TrackerNode(min_iou=0.1)
    for i in range(5):
        msg = _make_msg(seq=i, detections=[_det()])
        result = await tracker.process(msg)
    assert result is not None
    assert result.tracks[0].age == 5


# ---------------------------------------------------------------------------
# FilterNode
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_filter_passes_matching_detections() -> None:
    filt = FilterNode(class_names=["person"])
    msg = _make_msg(detections=[_det(cls="person"), _det(cls="car")])
    result = await filt.process(msg)
    assert result is not None
    assert len(result.detections) == 1
    assert result.detections[0].class_name == "person"


@pytest.mark.asyncio
async def test_filter_drops_when_no_match() -> None:
    """FilterNode should return None when no detection survives the filter."""
    filt = FilterNode(class_names=["person"])
    msg = _make_msg(detections=[_det(cls="car")])
    result = await filt.process(msg)
    assert result is None


@pytest.mark.asyncio
async def test_filter_passes_through_when_drop_if_empty_false() -> None:
    """drop_if_empty=False: filter the list but never drop the message."""
    filt = FilterNode(class_names=["person"], drop_if_empty=False)
    msg = _make_msg(detections=[_det(cls="car")])
    result = await filt.process(msg)
    assert result is not None
    assert result.detections == []


@pytest.mark.asyncio
async def test_filter_min_confidence() -> None:
    filt = FilterNode(min_confidence=0.8)
    dets = [_det(conf=0.9), _det(conf=0.5), _det(conf=0.85)]
    msg = _make_msg(detections=dets)
    result = await filt.process(msg)
    assert result is not None
    assert all(d.confidence >= 0.8 for d in result.detections)
    assert len(result.detections) == 2


@pytest.mark.asyncio
async def test_filter_no_filters_passes_all() -> None:
    """FilterNode with no filters set should pass every detection."""
    filt = FilterNode()
    dets = [_det(cls="person"), _det(cls="car"), _det(cls="bus")]
    msg = _make_msg(detections=dets)
    result = await filt.process(msg)
    assert result is not None
    assert len(result.detections) == 3


@pytest.mark.asyncio
async def test_filter_empty_detections_drops() -> None:
    """Message with no detections at all should be dropped by default."""
    filt = FilterNode()
    msg = _make_msg(detections=[])
    result = await filt.process(msg)
    assert result is None


# ---------------------------------------------------------------------------
# CameraNode
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_camera_reads_frames_from_file(tmp_path: Path) -> None:
    """CameraNode should emit N frames from a video file then stop."""
    from Sama.nodes.camera import CameraNode
    from Sama.pipeline.pipeline import Pipeline

    clip = _make_video(tmp_path / "test_clip.mp4", num_frames=10, size=(64, 64))

    frames_received: list[Any] = []

    from Sama.nodes.base import BaseNode

    class FrameCollector(BaseNode):
        name = "collector"

        async def process(self, msg: Message) -> Message | None:
            if msg.frame is not None:
                frames_received.append(msg.frame)
            return msg

    cam = CameraNode(clip, target_fps=100.0)
    collector = FrameCollector()
    pipeline = Pipeline(nodes=[cam, collector])
    cam.attach_pipeline(pipeline)

    await pipeline.run_async()

    assert len(frames_received) == 10
    assert frames_received[0].shape == (64, 64, 3)


@pytest.mark.asyncio
async def test_camera_stops_on_eof(tmp_path: Path) -> None:
    """Pipeline stops when video reaches end-of-file."""
    from Sama.nodes.camera import CameraNode
    from Sama.pipeline.pipeline import Pipeline

    clip = _make_video(tmp_path / "eof_clip.mp4", num_frames=5)
    cam = CameraNode(clip, target_fps=1000.0)
    pipeline = Pipeline(nodes=[cam])
    cam.attach_pipeline(pipeline)
    await pipeline.run_async()
    assert not pipeline._running


@pytest.mark.asyncio
async def test_camera_invalid_source_raises() -> None:
    """setup() should raise RuntimeError for a non-existent source."""
    from Sama.nodes.camera import CameraNode

    cam = CameraNode("nonexistent_source_12345.mp4")
    with pytest.raises(RuntimeError, match="cannot open"):
        await cam.setup()


# ---------------------------------------------------------------------------
# RecordNode
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_record_writes_video(tmp_path: Path) -> None:
    """RecordNode should create a valid video file."""
    from Sama.nodes.record import RecordNode

    out = tmp_path / "out.mp4"
    recorder = RecordNode(out, fps=10.0)

    for i in range(5):
        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        det = _det()
        msg = Message(seq=i, drone_id="d", pipeline_id="p", frame=frame, detections=[det])
        result = await recorder.process(msg)
        assert result is not None

    await recorder.teardown()
    assert out.exists()
    assert out.stat().st_size > 0


@pytest.mark.asyncio
async def test_record_none_frame_passes_through(tmp_path: Path) -> None:
    """RecordNode should pass through messages without frames."""
    from Sama.nodes.record import RecordNode

    recorder = RecordNode(tmp_path / "out.mp4")
    msg = Message(seq=0, drone_id="d", pipeline_id="p")
    result = await recorder.process(msg)
    assert result is not None


# ---------------------------------------------------------------------------
# Integration: full perception pipeline on synthetic clip
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_full_perception_pipeline(tmp_path: Path) -> None:
    """CameraNode → FilterNode (no-op) → TrackerNode on a synthetic clip."""
    from Sama.nodes.camera import CameraNode
    from Sama.pipeline.pipeline import Pipeline

    clip = _make_video(tmp_path / "perc_clip.mp4", num_frames=8, size=(64, 64))

    track_counts: list[int] = []

    from Sama.nodes.base import BaseNode

    class MockInferNode(BaseNode):
        """Injects a synthetic detection into every frame."""
        name = "mock-infer"

        async def process(self, msg: Message) -> Message | None:
            if msg.frame is not None:
                msg.detections = [_det()]
            return msg

    class TrackCounter(BaseNode):
        name = "track-counter"

        async def process(self, msg: Message) -> Message | None:
            track_counts.append(len(msg.tracks))
            return msg

    cam = CameraNode(clip, target_fps=1000.0)
    infer = MockInferNode()
    tracker = TrackerNode(min_iou=0.1)
    filt = FilterNode(class_names=["person"])
    counter = TrackCounter()

    pipeline = Pipeline(nodes=[cam, infer, filt, tracker, counter])
    cam.attach_pipeline(pipeline)
    await pipeline.run_async()

    # All 8 frames should pass through (synthetic detection is "person")
    assert len(track_counts) == 8
    # After first frame, exactly one track should exist for each frame
    assert all(c == 1 for c in track_counts)


# ---------------------------------------------------------------------------
# DepthNode
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_depth_node_populates_depth_map(tmp_path: Path) -> None:
    """DepthNode should populate msg.depth_map as a 2-D float32 array."""
    pytest.importorskip("openvino")
    from Sama.nodes.depth import DepthNode

    fixture_xml = Path(__file__).parent.parent / "fixtures" / "test_model.xml"

    with pytest.MonkeyPatch().context() as mp:
        mp.setattr("Sama.nodes.infer._CACHE_DIR", tmp_path / "cache")
        depth = DepthNode(model=fixture_xml, device="CPU")
        await depth.setup()

        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        msg = Message(seq=0, drone_id="d", pipeline_id="p", frame=frame)
        result = await depth.process(msg)
        await depth.teardown()

    assert result is not None
    assert result.depth_map is not None
    depth_map = result.depth_map
    assert depth_map.ndim == 2
    assert depth_map.dtype == np.float32
    assert depth_map.shape == (64, 64)


@pytest.mark.asyncio
async def test_depth_node_none_frame(tmp_path: Path) -> None:
    """DepthNode should pass through messages without frames."""
    pytest.importorskip("openvino")
    from Sama.nodes.depth import DepthNode

    fixture_xml = Path(__file__).parent.parent / "fixtures" / "test_model.xml"
    with pytest.MonkeyPatch().context() as mp:
        mp.setattr("Sama.nodes.infer._CACHE_DIR", tmp_path / "cache")
        depth = DepthNode(model=fixture_xml, device="CPU")
        await depth.setup()
        msg = Message(seq=0, drone_id="d", pipeline_id="p")
        result = await depth.process(msg)
        await depth.teardown()

    assert result is not None
    assert result.depth_map is None
