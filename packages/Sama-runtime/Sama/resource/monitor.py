"""ResourceMonitor — instrumentation-hook-based resource tracking.

Collects latency, memory, and CPU data via ``record()`` calls in
``Pipeline._run_node()``. The thermal coroutine is the ONLY background task.

Usage example::

    monitor = ResourceMonitor()
    await monitor.start()
    monitor.record("my-node", latency_ms=12.5, mem_delta=0.3, cpu_delta=1.2)
    snap = monitor.snapshot
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import platform
import sys
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path

import structlog
from Sama_models.schemas import ResourceSnapshot

logger = structlog.get_logger()


class ResourceMonitor:
    """Collects resource metrics via instrumentation hooks — never a polling loop.

    Usage example::

        monitor = ResourceMonitor(warn_threshold=80.0)
        await monitor.start()
        monitor.record("node-a", 5.0, 0.1, 2.0)
        print(monitor.snapshot.cpu_percent)
    """

    def __init__(self, warn_threshold: float = 80.0, history_max: int = 3600) -> None:
        self._warn_threshold = warn_threshold
        self._snapshot = ResourceSnapshot(timestamp=time.time())
        self._history: deque[ResourceSnapshot] = deque(maxlen=history_max)
        self._subscribers: list[Callable[[ResourceSnapshot], None]] = []
        self._running = False
        self._thermal_task: asyncio.Task[None] | None = None

    @property
    def snapshot(self) -> ResourceSnapshot:
        """Current resource snapshot (side-channel, never a Message).

        Usage example::

            snap = monitor.snapshot
        """
        return self._snapshot

    def subscribe(self, fn: Callable[[ResourceSnapshot], None]) -> None:
        """Register a callback to receive ResourceSnapshot updates.

        Usage example::

            monitor.subscribe(lambda snap: print(snap.cpu_percent))
        """
        self._subscribers.append(fn)

    def history(self, minutes: int = 5) -> list[ResourceSnapshot]:
        """Return snapshots from the last *minutes* minutes.

        Usage example::

            recent = monitor.history(minutes=10)
        """
        cutoff = time.time() - (minutes * 60)
        return [s for s in self._history if s.timestamp >= cutoff]

    def record(
        self,
        node_name: str,
        latency_ms: float,
        mem_delta: float,
        cpu_delta: float,
    ) -> None:
        """Record metrics from a single node execution (called by Pipeline._run_node).

        Usage example::

            monitor.record("infer-node", latency_ms=15.2, mem_delta=0.5, cpu_delta=3.1)
        """
        self._snapshot.node_latency_ms[node_name] = latency_ms
        self._snapshot.memory_used_mb = self.read_memory()
        self._snapshot.cpu_percent = self.read_cpu()
        self._snapshot.timestamp = time.time()

        self._history.append(self._snapshot.model_copy())
        for fn in self._subscribers:
            try:
                fn(self._snapshot)
            except Exception as exc:
                logger.warning("subscriber_error", exc_info=exc)

    def read_memory(self) -> float:
        """Read current process memory usage in MB.

        Usage example::

            mem_mb = monitor.read_memory()
        """
        try:
            if platform.system() == "Linux":
                with open("/proc/self/status") as f:
                    for line in f:
                        if line.startswith("VmRSS:"):
                            return float(line.split()[1]) / 1024.0
            if sys.platform != "win32":
                import resource as res

                usage = res.getrusage(res.RUSAGE_SELF)
                if platform.system() == "Darwin":
                    return float(usage.ru_maxrss) / (1024.0 * 1024.0)
                return float(usage.ru_maxrss) / 1024.0
        except Exception:
            pass
        return 0.0

    def read_cpu(self) -> float:
        """Read current process CPU usage as a rough percentage.

        Usage example::

            cpu_pct = monitor.read_cpu()
        """
        try:
            if platform.system() == "Linux":
                with open("/proc/self/stat") as f:
                    parts = f.read().split()
                utime = int(parts[13])
                stime = int(parts[14])
                total = utime + stime
                uptime_s = time.monotonic()
                cpu_count = os.cpu_count() or 1
                clk_tck: int = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100
                return float(total / clk_tck) / uptime_s * 100.0 / cpu_count
        except Exception:
            pass
        return 0.0

    async def start(self) -> None:
        """Start the thermal background coroutine.

        Usage example::

            await monitor.start()
        """
        self._running = True
        self._thermal_task = asyncio.create_task(self._thermal_coroutine())

    async def stop(self) -> None:
        """Stop the thermal coroutine.

        Usage example::

            await monitor.stop()
        """
        self._running = False
        if self._thermal_task is not None:
            self._thermal_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._thermal_task

    async def _thermal_coroutine(self) -> None:
        """Background task — reads thermal zone every 5 seconds (Linux only).

        Usage example::

            # Automatically started by monitor.start()
        """
        thermal_path = Path("/sys/class/thermal/thermal_zone0/temp")
        while self._running:
            try:
                if thermal_path.exists():
                    temp = int(thermal_path.read_text().strip()) / 1000.0
                    self._snapshot.temperature_c = temp
                    if temp > self._warn_threshold:
                        logger.warning("thermal_warning", temperature_c=temp)
                        for fn in self._subscribers:
                            with contextlib.suppress(Exception):
                                fn(self._snapshot)
            except Exception as exc:
                logger.debug("thermal_read_error", exc_info=exc)
            await asyncio.sleep(5.0)
