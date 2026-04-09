"""Benchmark harness — measure per-node latency and memory for any pipeline.

Runs a synthetic-frame source through the pipeline and collects timing from
:class:`~Sama.resource.monitor.ResourceMonitor`.  Reports p50/p95/p99
latency and peak memory.

Usage example::

    from models.benchmark.harness import BenchmarkHarness
    from Sama.nodes.infer import OVInferNode
    from Sama.postprocessors.omz_person_det import OMZPersonDetPostprocessor
    from Sama.pipeline.pipeline import Pipeline

    infer = OVInferNode(model="model.xml", postprocessor=OMZPersonDetPostprocessor())
    pipeline = Pipeline(nodes=[infer])

    report = BenchmarkHarness(pipeline, num_frames=200).run()
    report.print()
"""

from __future__ import annotations

import asyncio
import statistics
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from Sama.nodes.base import BaseNode
from Sama.pipeline.pipeline import Pipeline
from Sama_models.schemas import Message


@dataclass
class NodeStats:
    """Latency statistics for a single pipeline node."""

    node_name: str
    latencies_ms: list[float] = field(default_factory=list)

    @property
    def p50(self) -> float:
        return _percentile(self.latencies_ms, 0.50)

    @property
    def p95(self) -> float:
        return _percentile(self.latencies_ms, 0.95)

    @property
    def p99(self) -> float:
        return _percentile(self.latencies_ms, 0.99)

    @property
    def mean(self) -> float:
        return statistics.mean(self.latencies_ms) if self.latencies_ms else 0.0


@dataclass
class BenchmarkReport:
    """Complete benchmark results for a pipeline run.

    Usage example::

        report = harness.run()
        report.print()
    """

    num_frames: int
    total_elapsed_s: float
    node_stats: list[NodeStats]
    peak_memory_mb: float = 0.0

    @property
    def throughput_fps(self) -> float:
        return self.num_frames / self.total_elapsed_s if self.total_elapsed_s > 0 else 0.0

    def print(self) -> None:
        """Pretty-print the report to stdout.

        Usage example::

            report.print()
        """
        print(f"\nBenchmark  {self.num_frames} frames  "
              f"{self.throughput_fps:.1f} fps  "
              f"peak_mem={self.peak_memory_mb:.1f}MB\n")
        header = f"{'Node':<30} {'p50':>8} {'p95':>8} {'p99':>8} {'mean':>8}"
        print(header)
        print("-" * len(header))
        for s in self.node_stats:
            print(
                f"{s.node_name:<30} "
                f"{s.p50:>8.3f} "
                f"{s.p95:>8.3f} "
                f"{s.p99:>8.3f} "
                f"{s.mean:>8.3f}"
            )

    def as_dict(self) -> dict[str, Any]:
        """Serialise the report as a plain dict."""
        return {
            "num_frames": self.num_frames,
            "total_elapsed_s": self.total_elapsed_s,
            "throughput_fps": self.throughput_fps,
            "peak_memory_mb": self.peak_memory_mb,
            "nodes": [
                {
                    "name": s.node_name,
                    "p50_ms": s.p50,
                    "p95_ms": s.p95,
                    "p99_ms": s.p99,
                    "mean_ms": s.mean,
                }
                for s in self.node_stats
            ],
        }


class _InstrumentedNode(BaseNode):
    """Wraps an existing node and measures its ``process()`` time."""

    def __init__(self, inner: BaseNode) -> None:
        self._inner = inner
        self.name = inner.name
        self.stats = NodeStats(node_name=inner.name)

    async def setup(self) -> None:
        await self._inner.setup()

    async def teardown(self) -> None:
        await self._inner.teardown()

    async def process(self, msg: Message) -> Message | None:
        t0 = time.perf_counter()
        result = await self._inner.process(msg)
        elapsed = (time.perf_counter() - t0) * 1000
        self.stats.latencies_ms.append(elapsed)
        return result


class _SyntheticSource(BaseNode):
    """Emits *num_frames* synthetic frames then stops the pipeline."""

    name = "synthetic-source"

    def __init__(
        self,
        num_frames: int,
        pipeline: Pipeline,
        width: int,
        height: int,
    ) -> None:
        self._num_frames = num_frames
        self._pipeline = pipeline
        self._width = width
        self._height = height
        self._count = 0

    async def process(self, msg: Message) -> Message | None:
        if self._count >= self._num_frames:
            self._pipeline.stop()
            return None
        self._count += 1
        msg.frame = np.zeros((self._height, self._width, 3), dtype=np.uint8)
        return msg


class BenchmarkHarness:
    """Run a pipeline with synthetic frames and collect per-node latencies.

    Usage example::

        report = BenchmarkHarness(pipeline, num_frames=300, width=640, height=480).run()
        report.print()
    """

    def __init__(
        self,
        pipeline: Pipeline,
        *,
        num_frames: int = 200,
        width: int = 640,
        height: int = 480,
    ) -> None:
        self._source_pipeline = pipeline
        self._num_frames = num_frames
        self._width = width
        self._height = height

    def run(self) -> BenchmarkReport:
        """Execute the benchmark synchronously and return the report.

        Usage example::

            report = BenchmarkHarness(pipeline, num_frames=500).run()
        """
        return asyncio.run(self.run_async())

    async def run_async(self) -> BenchmarkReport:
        """Execute the benchmark asynchronously and return the report."""
        instrumented = [_InstrumentedNode(n) for n in self._source_pipeline.nodes]
        bench_pipeline = Pipeline(nodes=[])
        source = _SyntheticSource(self._num_frames, bench_pipeline, self._width, self._height)
        bench_pipeline.nodes = [source, *instrumented]

        try:
            import psutil  # noqa: PLC0415

            proc = psutil.Process()
        except ImportError:
            proc = None

        t_start = time.perf_counter()
        await bench_pipeline.run_async()
        elapsed = time.perf_counter() - t_start

        peak_mem = (proc.memory_info().rss / 1024 / 1024) if proc else 0.0

        return BenchmarkReport(
            num_frames=self._num_frames,
            total_elapsed_s=elapsed,
            node_stats=[node.stats for node in instrumented],
            peak_memory_mb=peak_mem,
        )


def _percentile(data: list[float], p: float) -> float:
    if not data:
        return 0.0
    sorted_data = sorted(data)
    idx = int(len(sorted_data) * p)
    return sorted_data[min(idx, len(sorted_data) - 1)]
