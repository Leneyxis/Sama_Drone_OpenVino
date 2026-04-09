"""Tests for ThrottleMiddleware, ModelSwapMiddleware, and SharedCoreMiddleware."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from Sama.middleware.model_swap import ModelSwapMiddleware
from Sama.middleware.throttle import ThrottleMiddleware
from Sama.nodes.base import BaseNode
from Sama.pipeline.pipeline import Pipeline
from Sama_models.schemas import Message, ResourceSnapshot

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

FIXTURE_XML = Path(__file__).parent.parent / "fixtures" / "test_model.xml"


def _snap(
    cpu: float = 0.0,
    memory_avail: float = 1000.0,
    battery: float = 100.0,
    temp: float = 0.0,
) -> ResourceSnapshot:
    return ResourceSnapshot(
        cpu_percent=cpu,
        memory_avail_mb=memory_avail,
        battery_percent=battery,
        temperature_c=temp,
    )


class CounterSource(BaseNode):
    name = "counter-source"

    def __init__(self, total: int = 5) -> None:
        self.total = total
        self._count = 0
        self._pipeline: Pipeline | None = None

    def attach(self, p: Pipeline) -> None:
        self._pipeline = p

    async def process(self, msg: Message) -> Message | None:
        self._count += 1
        if self._count >= self.total and self._pipeline:
            self._pipeline.stop()
        return msg


class CollectorNode(BaseNode):
    name = "collector"

    def __init__(self) -> None:
        self.received: list[Message] = []

    async def process(self, msg: Message) -> Message | None:
        self.received.append(msg)
        return msg


# ---------------------------------------------------------------------------
# ThrottleMiddleware
# ---------------------------------------------------------------------------


def test_throttle_no_skip_when_load_low() -> None:
    """skip_n starts at 0; should_skip always returns False under light load."""
    throttle = ThrottleMiddleware(cpu_high=80.0, cpu_low=50.0)
    assert throttle.skip_n == 0
    for seq in range(100):
        assert not throttle.should_skip(seq)


def test_throttle_skip_increases_on_high_cpu() -> None:
    """on_resource_update should increment skip_n when CPU is high."""
    throttle = ThrottleMiddleware(cpu_high=80.0, cpu_low=50.0, max_skip=4)
    assert throttle.skip_n == 0

    throttle.on_resource_update(_snap(cpu=85.0))
    assert throttle.skip_n == 1

    throttle.on_resource_update(_snap(cpu=90.0))
    assert throttle.skip_n == 2


def test_throttle_skip_decreases_on_low_cpu() -> None:
    """on_resource_update should decrement skip_n when CPU drops."""
    throttle = ThrottleMiddleware(cpu_high=80.0, cpu_low=50.0, max_skip=4)
    throttle.on_resource_update(_snap(cpu=90.0))
    throttle.on_resource_update(_snap(cpu=90.0))
    assert throttle.skip_n == 2

    throttle.on_resource_update(_snap(cpu=30.0))
    assert throttle.skip_n == 1

    throttle.on_resource_update(_snap(cpu=30.0))
    assert throttle.skip_n == 0

    # Does not go below zero
    throttle.on_resource_update(_snap(cpu=30.0))
    assert throttle.skip_n == 0


def test_throttle_respects_max_skip() -> None:
    """skip_n must not exceed max_skip."""
    throttle = ThrottleMiddleware(cpu_high=80.0, cpu_low=50.0, max_skip=2)
    for _ in range(10):
        throttle.on_resource_update(_snap(cpu=95.0))
    assert throttle.skip_n == 2


def test_throttle_skips_correct_frames() -> None:
    """With skip_n=1 every 2nd frame should be kept (seq % 2 == 0)."""
    throttle = ThrottleMiddleware()
    throttle.on_resource_update(_snap(cpu=95.0))
    assert throttle.skip_n == 1

    kept = [seq for seq in range(10) if not throttle.should_skip(seq)]
    assert kept == [0, 2, 4, 6, 8]


def test_throttle_skips_frames_under_load_integration() -> None:
    """With skip_n=2, only every 3rd frame is kept."""
    throttle = ThrottleMiddleware(cpu_high=50.0, max_skip=8)
    throttle.on_resource_update(_snap(cpu=95.0))
    throttle.on_resource_update(_snap(cpu=95.0))
    assert throttle.skip_n == 2

    kept = [seq for seq in range(9) if not throttle.should_skip(seq)]
    assert kept == [0, 3, 6]


def test_throttle_high_temp_increases_skip() -> None:
    """High temperature should also trigger frame skipping."""
    throttle = ThrottleMiddleware(cpu_high=80.0, cpu_low=50.0, temp_high=80.0)
    assert throttle.skip_n == 0
    throttle.on_resource_update(_snap(cpu=40.0, temp=85.0))  # low CPU but high temp
    assert throttle.skip_n == 1


@pytest.mark.asyncio
async def test_throttle_reduces_frames_in_pipeline() -> None:
    """Pipeline with ThrottleMiddleware at skip_n=1 should deliver ~half frames."""
    # cpu_low=-1.0 ensures on_resource_update never reduces skip_n back to 0
    # (CPU reads as 0.0 on Windows; setting a negative floor prevents drift)
    throttle = ThrottleMiddleware(cpu_high=80.0, cpu_low=-1.0)
    throttle._skip_n = 1

    source = CounterSource(total=10)
    collector = CollectorNode()
    pipeline = Pipeline(nodes=[source, collector], middleware=[throttle])
    source.attach(pipeline)
    await pipeline.run_async()

    # With skip_n=1 every other frame is dropped: seqs 0,2,4,6,8 pass (5 of 10)
    assert len(collector.received) == 5


# ---------------------------------------------------------------------------
# ModelSwapMiddleware
# ---------------------------------------------------------------------------


def test_model_swap_flags_downgrade_on_low_memory() -> None:
    """on_resource_update should flag a pending downgrade when memory is low."""
    swap = ModelSwapMiddleware(
        downgrade_model="light.xml",
        upgrade_model="heavy.xml",
        memory_low_mb=200,
    )
    assert swap._pending_swap is None
    assert not swap._degraded

    swap.on_resource_update(_snap(memory_avail=100.0, battery=100.0))
    assert swap._pending_swap == Path("light.xml")
    assert swap._degraded


def test_model_swap_flags_downgrade_on_low_battery() -> None:
    """on_resource_update should flag a pending downgrade on low battery."""
    swap = ModelSwapMiddleware(
        downgrade_model="light.xml",
        battery_low_pct=20,
    )
    swap.on_resource_update(_snap(memory_avail=5000.0, battery=10.0))
    assert swap._pending_swap == Path("light.xml")


def test_model_swap_flags_upgrade_on_recovery() -> None:
    """After downgrade, conditions recovering above 1.5× threshold should flag upgrade."""
    swap = ModelSwapMiddleware(
        downgrade_model="light.xml",
        upgrade_model="heavy.xml",
        memory_low_mb=200,
        battery_low_pct=20,
    )
    swap.on_resource_update(_snap(memory_avail=100.0, battery=100.0))
    assert swap._degraded

    # Recovery
    swap.on_resource_update(_snap(memory_avail=400.0, battery=50.0))
    assert swap._pending_swap == Path("heavy.xml")
    assert not swap._degraded


def test_model_swap_no_upgrade_without_upgrade_model() -> None:
    """No upgrade swap when upgrade_model is not set."""
    swap = ModelSwapMiddleware(downgrade_model="light.xml")
    swap.on_resource_update(_snap(memory_avail=100.0))
    assert swap._degraded

    swap.on_resource_update(_snap(memory_avail=9999.0, battery=100.0))
    # No upgrade model — should remain degraded
    assert swap._degraded


def test_model_swap_should_skip_applies_reload() -> None:
    """should_skip() should call reload() on all OVInferNodes when swap is pending."""
    mock_node = MagicMock()
    mock_node.name = "ov-infer"

    swap = ModelSwapMiddleware(downgrade_model="light.xml")
    swap._infer_nodes = [mock_node]
    swap._pending_swap = Path("light.xml")

    result = swap.should_skip(0)
    assert not result
    mock_node.reload.assert_called_once_with(Path("light.xml"))
    assert swap._pending_swap is None


def test_model_swap_should_skip_no_op_without_pending() -> None:
    """should_skip() should do nothing when no swap is pending."""
    mock_node = MagicMock()
    swap = ModelSwapMiddleware(downgrade_model="light.xml")
    swap._infer_nodes = [mock_node]
    swap._pending_swap = None

    swap.should_skip(5)
    mock_node.reload.assert_not_called()


@pytest.mark.asyncio
async def test_model_swap_on_pipeline_start_collects_infer_nodes(tmp_path: Path) -> None:
    """on_pipeline_start should populate _infer_nodes with OVInferNode instances."""
    pytest.importorskip("openvino")
    from Sama.nodes.infer import OVInferNode
    from Sama.postprocessors.omz_person_det import OMZPersonDetPostprocessor

    infer = OVInferNode(model=FIXTURE_XML, postprocessor=OMZPersonDetPostprocessor())
    source = CounterSource(total=1)

    swap = ModelSwapMiddleware(downgrade_model=FIXTURE_XML)
    pipeline_mock = MagicMock()
    pipeline_mock.nodes = [source, infer]

    await swap.on_pipeline_start(pipeline_mock)
    assert infer in swap._infer_nodes
    assert source not in swap._infer_nodes


# ---------------------------------------------------------------------------
# SharedCoreMiddleware
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_shared_core_injects_same_core(tmp_path: Path) -> None:
    """on_pipeline_start should inject the same Core into all OVInferNodes."""
    pytest.importorskip("openvino")
    from Sama.middleware.shared_core import SharedCoreMiddleware
    from Sama.nodes.infer import OVInferNode
    from Sama.postprocessors.omz_person_det import OMZPersonDetPostprocessor

    infer1 = OVInferNode(model=FIXTURE_XML, postprocessor=OMZPersonDetPostprocessor())
    infer2 = OVInferNode(model=FIXTURE_XML, postprocessor=OMZPersonDetPostprocessor())

    pipeline_mock = MagicMock()
    pipeline_mock.nodes = [infer1, infer2]
    pipeline_mock.context = {}

    shared = SharedCoreMiddleware()
    await shared.on_pipeline_start(pipeline_mock)

    assert infer1._ov_core is infer2._ov_core
    assert pipeline_mock.context["ov_core"] is infer1._ov_core


@pytest.mark.asyncio
async def test_shared_core_stored_in_context(tmp_path: Path) -> None:
    """The shared Core should be accessible via pipeline.context."""
    pytest.importorskip("openvino")
    from Sama.middleware.shared_core import SharedCoreMiddleware
    from Sama.nodes.infer import OVInferNode
    from Sama.postprocessors.omz_person_det import OMZPersonDetPostprocessor

    infer = OVInferNode(model=FIXTURE_XML, postprocessor=OMZPersonDetPostprocessor())
    pipeline_mock = MagicMock()
    pipeline_mock.nodes = [infer]
    pipeline_mock.context = {}

    shared = SharedCoreMiddleware()
    await shared.on_pipeline_start(pipeline_mock)
    assert "ov_core" in pipeline_mock.context


@pytest.mark.asyncio
async def test_shared_core_cleared_on_stop() -> None:
    """on_pipeline_stop should clear the Core from context."""
    pytest.importorskip("openvino")
    from Sama.middleware.shared_core import SharedCoreMiddleware

    pipeline_mock = MagicMock()
    pipeline_mock.nodes = []
    pipeline_mock.context = {"ov_core": object()}

    shared = SharedCoreMiddleware()
    shared._core = pipeline_mock.context["ov_core"]
    await shared.on_pipeline_stop(pipeline_mock)

    assert "ov_core" not in pipeline_mock.context
    assert shared._core is None


@pytest.mark.asyncio
async def test_shared_core_two_infer_nodes_share_one_core_e2e(tmp_path: Path) -> None:
    """Integration: two OVInferNodes share one Core and both compile successfully."""
    pytest.importorskip("openvino")
    from Sama.middleware.shared_core import SharedCoreMiddleware
    from Sama.nodes.infer import OVInferNode
    from Sama.postprocessors.omz_person_det import OMZPersonDetPostprocessor

    with patch("Sama.nodes.infer._CACHE_DIR", tmp_path / "cache"):
        infer1 = OVInferNode(
            model=FIXTURE_XML, postprocessor=OMZPersonDetPostprocessor(), device="CPU"
        )
        infer2 = OVInferNode(
            model=FIXTURE_XML, postprocessor=OMZPersonDetPostprocessor(), device="CPU"
        )

        source = CounterSource(total=3)
        pipeline = Pipeline(
            nodes=[source, infer1, infer2],
            middleware=[SharedCoreMiddleware()],
        )
        source.attach(pipeline)
        await pipeline.run_async()

    assert infer1._ov_core is infer2._ov_core
