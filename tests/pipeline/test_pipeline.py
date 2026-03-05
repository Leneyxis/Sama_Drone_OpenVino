"""Tests for Pipeline runtime."""

from __future__ import annotations

import asyncio

import pytest

from Sama_models.schemas import Message
from Sama.nodes.base import BaseNode
from Sama.pipeline.pipeline import Pipeline


class CounterNode(BaseNode):
    """Source node that emits N messages then stops the pipeline."""

    name = "counter-source"

    def __init__(self, total: int = 10) -> None:
        self.total = total
        self._count = 0
        self._pipeline: Pipeline | None = None

    def attach_pipeline(self, pipeline: Pipeline) -> None:
        self._pipeline = pipeline

    async def process(self, msg: Message) -> Message | None:
        self._count += 1
        if self._count >= self.total and self._pipeline:
            self._pipeline.stop()
        msg.meta["counter"] = self._count
        return msg


class CollectorNode(BaseNode):
    """Sink node that collects all received messages."""

    name = "collector"

    def __init__(self) -> None:
        self.messages: list[Message] = []

    async def process(self, msg: Message) -> Message | None:
        self.messages.append(msg)
        return msg


class CrashNode(BaseNode):
    """Node that crashes on the 5th message."""

    name = "crash"

    def __init__(self) -> None:
        self._count = 0

    async def process(self, msg: Message) -> Message | None:
        self._count += 1
        if self._count == 5:
            raise RuntimeError("intentional crash")
        return msg


@pytest.mark.asyncio
async def test_passthrough_1000_messages() -> None:
    source = CounterNode(total=1000)
    collector = CollectorNode()
    pipeline = Pipeline(nodes=[source, collector])
    source.attach_pipeline(pipeline)
    await pipeline.run_async()
    assert len(collector.messages) == 1000


@pytest.mark.asyncio
async def test_snapshot_populated() -> None:
    source = CounterNode(total=10)
    collector = CollectorNode()
    pipeline = Pipeline(nodes=[source, collector])
    source.attach_pipeline(pipeline)
    await pipeline.run_async()
    snap = pipeline.resources.snapshot
    assert "counter-source" in snap.node_latency_ms or "collector" in snap.node_latency_ms


@pytest.mark.asyncio
async def test_error_isolation() -> None:
    source = CounterNode(total=10)
    crash = CrashNode()
    collector = CollectorNode()
    pipeline = Pipeline(nodes=[source, crash, collector])
    source.attach_pipeline(pipeline)
    await pipeline.run_async()
    assert len(collector.messages) == 9


@pytest.mark.asyncio
async def test_pipeline_stop() -> None:
    source = CounterNode(total=5)
    collector = CollectorNode()
    pipeline = Pipeline(nodes=[source, collector])
    source.attach_pipeline(pipeline)
    await pipeline.run_async()
    assert len(collector.messages) == 5
