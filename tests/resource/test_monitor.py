"""Tests for ResourceMonitor."""

from __future__ import annotations

import pytest

from Sama.resource.monitor import ResourceMonitor


@pytest.mark.asyncio
async def test_snapshot_populated() -> None:
    monitor = ResourceMonitor()
    await monitor.start()
    monitor.record("node-a", latency_ms=5.0, mem_delta=0.1, cpu_delta=1.0)
    monitor.record("node-b", latency_ms=10.0, mem_delta=0.2, cpu_delta=2.0)
    snap = monitor.snapshot
    assert "node-a" in snap.node_latency_ms
    assert "node-b" in snap.node_latency_ms
    await monitor.stop()


@pytest.mark.asyncio
async def test_subscribe_callback() -> None:
    monitor = ResourceMonitor()
    await monitor.start()
    received: list[float] = []
    monitor.subscribe(lambda snap: received.append(snap.node_latency_ms.get("x", 0.0)))
    monitor.record("x", latency_ms=7.5, mem_delta=0.0, cpu_delta=0.0)
    assert len(received) == 1
    assert received[0] == 7.5
    await monitor.stop()


@pytest.mark.asyncio
async def test_history() -> None:
    monitor = ResourceMonitor()
    await monitor.start()
    for i in range(5):
        monitor.record(f"node-{i}", latency_ms=float(i), mem_delta=0.0, cpu_delta=0.0)
    history = monitor.history(minutes=1)
    assert len(history) == 5
    await monitor.stop()


@pytest.mark.asyncio
async def test_read_memory_returns_float() -> None:
    monitor = ResourceMonitor()
    mem = monitor.read_memory()
    assert isinstance(mem, float)


@pytest.mark.asyncio
async def test_read_cpu_returns_float() -> None:
    monitor = ResourceMonitor()
    cpu = monitor.read_cpu()
    assert isinstance(cpu, float)
