"""ModelSwapMiddleware — auto-downgrade / upgrade OVInferNode under resource pressure.

When ``on_resource_update`` detects low memory or low battery, the middleware
flags a pending model downgrade.  The actual ``OVInferNode.reload()`` call is
made in ``should_skip()`` — which is invoked by the Pipeline before every
frame, so the swap happens between frames with no dropped messages.

Because ``OVInferNode.reload()`` submits compilation to a background thread
and returns immediately, the hot-path is not blocked.

Design note — ``on_resource_update`` stays sync (see Phase 4 plan):
  ModelSwapMiddleware schedules the reload by setting a flag; ``should_skip``
  applies it.  This avoids making every middleware async.

Usage example::

    from Sama.middleware.model_swap import ModelSwapMiddleware
    from Sama.pipeline.pipeline import Pipeline

    swap = ModelSwapMiddleware(
        downgrade_model="path/to/lighter.xml",
        upgrade_model="path/to/heavier.xml",
        memory_low_mb=200,
        battery_low_pct=20,
    )
    pipeline = Pipeline(nodes=[source, infer_node], middleware=[swap])
    pipeline.run()
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import structlog
from Sama_models.schemas import ResourceSnapshot

from Sama.middleware.base import BaseMiddleware

if TYPE_CHECKING:
    from Sama.nodes.infer import OVInferNode
    from Sama.pipeline.pipeline import Pipeline

logger = structlog.get_logger()


class ModelSwapMiddleware(BaseMiddleware):
    """Auto-swap OVInferNode models under memory / battery pressure.

    Usage example::

        swap = ModelSwapMiddleware(
            downgrade_model="light.xml",
            upgrade_model="heavy.xml",
        )
        pipeline = Pipeline(nodes=[source, infer], middleware=[swap])
        pipeline.run()
    """

    def __init__(
        self,
        downgrade_model: str | Path,
        upgrade_model: str | Path | None = None,
        memory_low_mb: float = 200.0,
        battery_low_pct: float = 20.0,
    ) -> None:
        self._downgrade_model = Path(downgrade_model)
        self._upgrade_model = Path(upgrade_model) if upgrade_model is not None else None
        self._memory_low_mb = memory_low_mb
        self._battery_low_pct = battery_low_pct

        self._pending_swap: Path | None = None
        self._degraded: bool = False
        self._infer_nodes: list[OVInferNode] = []

    async def on_pipeline_start(self, pipeline: Pipeline) -> None:
        """Collect OVInferNode references from the pipeline.

        Usage example::

            # Called automatically by Pipeline.run_async()
        """
        from Sama.nodes.infer import OVInferNode  # noqa: PLC0415
        from Sama.omz.resolver import _walk_nodes  # noqa: PLC0415

        self._infer_nodes = [
            n for n in _walk_nodes(pipeline.nodes) if isinstance(n, OVInferNode)
        ]

    def on_resource_update(self, snap: ResourceSnapshot) -> None:
        """Flag a pending swap when resources are low or recover.

        - **Downgrade**: memory_avail_mb < *memory_low_mb* OR battery < *battery_low_pct*.
        - **Upgrade**: back above 1.5× thresholds (hysteresis) if *upgrade_model* given.

        Usage example::

            swap.on_resource_update(snapshot)
        """
        if not self._degraded:
            if (
                snap.memory_avail_mb > 0
                and snap.memory_avail_mb < self._memory_low_mb
            ) or (
                snap.battery_percent > 0
                and snap.battery_percent < self._battery_low_pct
            ):
                logger.info(
                    "model_swap_downgrade_flagged",
                    memory_avail_mb=snap.memory_avail_mb,
                    battery_percent=snap.battery_percent,
                )
                self._pending_swap = self._downgrade_model
                self._degraded = True
        else:
            if self._upgrade_model is not None:
                recovery_memory = self._memory_low_mb * 1.5
                recovery_battery = self._battery_low_pct * 1.5
                if (
                    snap.memory_avail_mb >= recovery_memory
                    and snap.battery_percent >= recovery_battery
                ):
                    logger.info(
                        "model_swap_upgrade_flagged",
                        memory_avail_mb=snap.memory_avail_mb,
                    )
                    self._pending_swap = self._upgrade_model
                    self._degraded = False

    def should_skip(self, seq: int) -> bool:
        """Apply any pending model swap before processing this frame.

        Returns ``False`` always — this middleware never drops frames.

        Usage example::

            # Called automatically by Pipeline per frame.
        """
        if self._pending_swap is not None:
            swap_to = self._pending_swap
            self._pending_swap = None
            for node in self._infer_nodes:
                try:
                    node.reload(swap_to)
                except Exception as exc:
                    logger.error(
                        "model_swap_reload_failed",
                        node=node.name,
                        exc_info=exc,
                    )
        return False
