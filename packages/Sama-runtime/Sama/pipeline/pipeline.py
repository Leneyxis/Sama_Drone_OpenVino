"""Core pipeline runtime — async node scheduler with instrumentation hooks.

Usage example::

    from Sama.pipeline import Pipeline
    from Sama.nodes.base import BaseNode
    from Sama_models.schemas import Message

    pipeline = Pipeline(nodes=[MyNode()], middleware=[])
    pipeline.run()
"""

from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING

import structlog
from Sama_models.schemas import Message, ResourceBudget

from Sama.resource.monitor import ResourceMonitor

if TYPE_CHECKING:
    from Sama.middleware.base import BaseMiddleware
    from Sama.nodes.base import BaseNode

logger = structlog.get_logger()


class Pipeline:
    """Async pipeline that chains nodes and collects resource metrics.

    Usage example::

        pipeline = Pipeline(
            nodes=[CameraNode(), OVInferNode(task='person-detection')],
            middleware=[ThrottleMiddleware()],
        )
        pipeline.run()
    """

    def __init__(
        self,
        nodes: list[BaseNode],
        middleware: list[BaseMiddleware] | None = None,
        *,
        pipeline_id: str = "default",
        drone_id: str = "drone-0",
        budget: ResourceBudget | None = None,
        max_queue_depth: int = 64,
        drop_policy: str = "oldest",
    ) -> None:
        self.nodes = nodes
        self.middleware = middleware or []
        self.pipeline_id = pipeline_id
        self.drone_id = drone_id
        self.budget = budget or ResourceBudget()
        self.max_queue_depth = max_queue_depth
        self.drop_policy = drop_policy

        self._monitor = ResourceMonitor()
        self._running = False
        self._context: dict[str, object] = {}

        for node in self.nodes:
            attach = getattr(node, "attach_pipeline", None)
            if callable(attach):
                attach(self)

    @property
    def resources(self) -> ResourceMonitor:
        """Side-channel access to the ResourceMonitor for this pipeline.

        Usage example::

            snap = pipeline.resources.snapshot
        """
        return self._monitor

    @property
    def context(self) -> dict[str, object]:
        """Shared mutable context dict available to nodes and middleware.

        Usage example::

            pipeline.context["ov_core"] = ov.Core()
        """
        return self._context

    async def run_async(self) -> None:
        """Start the pipeline and process messages until the source is exhausted or stopped.

        Usage example::

            await pipeline.run_async()
        """
        self._running = True
        await self._monitor.start()

        try:
            for mw in self.middleware:
                await mw.on_pipeline_start(self)

            for node in self.nodes:
                await node.setup()

            source = self.nodes[0]
            downstream = self.nodes[1:]

            seq = 0
            while self._running:
                msg = Message(
                    seq=seq,
                    drone_id=self.drone_id,
                    pipeline_id=self.pipeline_id,
                    timestamp=time.time(),
                )

                try:
                    msg = await self._run_node(source, msg)
                except Exception:
                    seq += 1
                    continue

                if msg is None:
                    seq += 1
                    continue

                skip = any(mw.should_skip(msg.seq) for mw in self.middleware)
                if skip:
                    seq += 1
                    continue

                for node in downstream:
                    if msg is None:
                        break
                    try:
                        msg = await self._run_node(node, msg)
                    except Exception:
                        break

                seq += 1

        finally:
            for node in self.nodes:
                try:
                    await node.teardown()
                except Exception as exc:
                    logger.error("teardown_error", node_name=node.name, exc_info=exc)

            for mw in self.middleware:
                try:
                    await mw.on_pipeline_stop(self)
                except Exception as exc:
                    logger.error("middleware_stop_error", exc_info=exc)

            await self._monitor.stop()
            self._running = False

    def run(self) -> None:
        """Synchronous wrapper around :meth:`run_async`.

        Usage example::

            pipeline.run()
        """
        asyncio.run(self.run_async())

    def stop(self) -> None:
        """Signal the pipeline to stop after the current frame.

        Usage example::

            pipeline.stop()
        """
        self._running = False

    async def _run_node(self, node: BaseNode, msg: Message) -> Message | None:
        """Execute a single node with instrumentation hooks.

        Usage example::

            result = await pipeline._run_node(my_node, msg)
        """
        t0 = time.perf_counter()
        mem_before = self._monitor.read_memory()
        cpu_before = self._monitor.read_cpu()

        try:
            result = await node.process(msg)
        except Exception as exc:
            node.on_error(exc, msg)
            raise

        latency_ms = (time.perf_counter() - t0) * 1000
        mem_delta = self._monitor.read_memory() - mem_before
        cpu_delta = self._monitor.read_cpu() - cpu_before

        self._monitor.record(
            node_name=node.name,
            latency_ms=latency_ms,
            mem_delta=mem_delta,
            cpu_delta=cpu_delta,
        )

        snap = self._monitor.snapshot
        for mw in self.middleware:
            mw.on_resource_update(snap)

        return result
