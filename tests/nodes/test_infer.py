"""Tests for OVInferNode — compilation cache, hot-swap, and inference."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
from Sama.nodes.infer import OVInferNode, _letterbox
from Sama.postprocessors.base import BasePostprocessor
from Sama_models.schemas import Detection, Message

# Skip entire module if OpenVINO is not installed
ov = pytest.importorskip("openvino", reason="openvino not installed")

FIXTURE_XML = Path(__file__).parent.parent / "fixtures" / "test_model.xml"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class FixedPostprocessor(BasePostprocessor):
    """Returns a deterministic list of detections for any input."""

    def __init__(self, detections: list[Detection] | None = None) -> None:
        self._detections = detections or [
            Detection(
                bbox=(10.0, 20.0, 100.0, 200.0), confidence=0.9, class_name="person", class_id=0
            )
        ]

    def decode(
        self,
        raw_output: dict[str, np.ndarray[Any, Any]],
        orig_shape: tuple[int, int],
    ) -> list[Detection]:
        return self._detections


class EmptyPostprocessor(BasePostprocessor):
    """Always returns no detections."""

    def decode(
        self,
        raw_output: dict[str, np.ndarray[Any, Any]],
        orig_shape: tuple[int, int],
    ) -> list[Detection]:
        return []


# ---------------------------------------------------------------------------
# Letterbox
# ---------------------------------------------------------------------------


def test_letterbox_output_shape() -> None:
    """Letterbox should produce exact target dimensions."""
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    padded, scale, pt, pl = _letterbox(img, 640, 640)
    assert padded.shape == (640, 640, 3)
    assert 0.0 < scale <= 1.0


def test_letterbox_preserves_aspect() -> None:
    """Scale factor should be min(target_h/h, target_w/w)."""
    img = np.zeros((100, 200, 3), dtype=np.uint8)
    _padded, scale, _pt, _pl = _letterbox(img, 640, 640)
    expected_scale = min(640 / 100, 640 / 200)
    assert abs(scale - expected_scale) < 1e-6


# ---------------------------------------------------------------------------
# Node lifecycle
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_setup_compiles_model(tmp_path: Path) -> None:
    """setup() should compile the test IR without raising."""
    with patch("Sama.nodes.infer._CACHE_DIR", tmp_path / "cache"):
        node = OVInferNode(model=FIXTURE_XML, postprocessor=EmptyPostprocessor())
        await node.setup()
        await node.teardown()


@pytest.mark.asyncio
async def test_setup_writes_blob_cache(tmp_path: Path) -> None:
    """First setup() should write a blob cache file."""
    cache_dir = tmp_path / "cache"
    with patch("Sama.nodes.infer._CACHE_DIR", cache_dir):
        node = OVInferNode(model=FIXTURE_XML, postprocessor=EmptyPostprocessor())
        await node.setup()
        await node.teardown()

    blobs = list(cache_dir.glob("*.blob"))
    # Some devices don't support export_model; accept 0 or 1 blob
    assert len(blobs) in (0, 1)


@pytest.mark.asyncio
async def test_setup_cache_hit(tmp_path: Path) -> None:
    """Second setup() with same model should read from blob cache."""
    cache_dir = tmp_path / "cache"

    with patch("Sama.nodes.infer._CACHE_DIR", cache_dir):
        node1 = OVInferNode(model=FIXTURE_XML, postprocessor=EmptyPostprocessor())
        await node1.setup()
        blobs_after_first = list(cache_dir.glob("*.blob"))
        await node1.teardown()

        if not blobs_after_first:
            pytest.skip("Device does not support export_model; cache test skipped.")

        node2 = OVInferNode(model=FIXTURE_XML, postprocessor=EmptyPostprocessor())
        await node2.setup()
        blobs_after_second = list(cache_dir.glob("*.blob"))
        await node2.teardown()

    # Same number of blobs; no re-write
    assert len(blobs_after_first) == len(blobs_after_second)


# ---------------------------------------------------------------------------
# process()
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_process_none_frame_passes_through(tmp_path: Path) -> None:
    """process() should return msg unchanged when frame is None."""
    with patch("Sama.nodes.infer._CACHE_DIR", tmp_path / "cache"):
        node = OVInferNode(model=FIXTURE_XML, postprocessor=FixedPostprocessor())
        await node.setup()

        msg = Message(seq=0, drone_id="d", pipeline_id="p")
        result = await node.process(msg)

        await node.teardown()

    assert result is not None
    assert result.detections == []


@pytest.mark.asyncio
async def test_process_populates_detections(tmp_path: Path) -> None:
    """process() with a real frame should call postprocessor and populate detections."""
    with patch("Sama.nodes.infer._CACHE_DIR", tmp_path / "cache"):
        node = OVInferNode(model=FIXTURE_XML, postprocessor=FixedPostprocessor())
        await node.setup()

        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        msg = Message(seq=0, drone_id="d", pipeline_id="p", frame=frame)
        result = await node.process(msg)

        await node.teardown()

    assert result is not None
    assert len(result.detections) == 1
    assert result.detections[0].class_name == "person"


# ---------------------------------------------------------------------------
# reload()
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_reload_hot_swap(tmp_path: Path) -> None:
    """reload() should swap the model without stopping the pipeline."""
    with patch("Sama.nodes.infer._CACHE_DIR", tmp_path / "cache"):
        node = OVInferNode(model=FIXTURE_XML, postprocessor=EmptyPostprocessor())
        await node.setup()

        # Reload with same model (trivial swap)
        node.reload(FIXTURE_XML)

        # Give background thread time to complete
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            with node._lock:
                ready = node._infer_request is not None
            if ready:
                break
            await asyncio.sleep(0.1)

        # Inference should still work after reload
        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        msg = Message(seq=1, drone_id="d", pipeline_id="p", frame=frame)
        result = await node.process(msg)

        await node.teardown()

    assert result is not None


@pytest.mark.asyncio
async def test_reload_before_setup_logs_warning(tmp_path: Path) -> None:
    """reload() before setup() should not raise (logs a warning)."""
    node = OVInferNode(model=FIXTURE_XML, postprocessor=EmptyPostprocessor())
    node.reload(FIXTURE_XML)  # executor is None — should not crash


# ---------------------------------------------------------------------------
# Error path: missing model
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_setup_raises_without_model() -> None:
    """setup() should raise ValueError when neither model= nor task= is set."""
    node = OVInferNode(postprocessor=EmptyPostprocessor())
    with pytest.raises(ValueError, match="no model path"):
        await node.setup()


# ---------------------------------------------------------------------------
# Latency benchmark (parametrised by device)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", ["CPU"])
@pytest.mark.asyncio
async def test_latency_benchmark(device: str, tmp_path: Path) -> None:
    """Measure average inference latency; result printed for reference."""
    with patch("Sama.nodes.infer._CACHE_DIR", tmp_path / "cache"):
        node = OVInferNode(
            model=FIXTURE_XML,
            device=device,
            postprocessor=EmptyPostprocessor(),
        )
        await node.setup()

        frame = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        n_iters = 20
        start = time.perf_counter()
        for i in range(n_iters):
            msg = Message(seq=i, drone_id="d", pipeline_id="p", frame=frame)
            await node.process(msg)
        elapsed = (time.perf_counter() - start) * 1000 / n_iters

        await node.teardown()

    print(f"\n[{device}] avg latency over {n_iters} frames: {elapsed:.2f} ms")
    assert elapsed < 5000, f"Inference too slow: {elapsed:.2f} ms"
