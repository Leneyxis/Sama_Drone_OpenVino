"""Abstract base class for all pipeline middleware in Sama-runtime."""

from __future__ import annotations

from abc import ABC
from typing import TYPE_CHECKING

from Sama_models.schemas import ResourceSnapshot

if TYPE_CHECKING:
    from Sama.pipeline.pipeline import Pipeline


class BaseMiddleware(ABC):
    """Abstract base for optional, opt-in pipeline middleware.

    Middleware is NEVER active unless explicitly passed to::

        Pipeline(nodes=[...], middleware=[MyMiddleware()])

    Middleware hooks:
    - ``on_pipeline_start`` — runs once at startup (e.g., resolve OMZ models)
    - ``on_pipeline_stop``  — runs once at shutdown (e.g., flush buffers)
    - ``on_resource_update`` — called by Pipeline when ResourceMonitor emits a snapshot
    - ``should_skip``       — called per-message; return True to drop before any work

    Usage example::

        class LoggingMiddleware(BaseMiddleware):
            async def on_pipeline_start(self, pipeline: Pipeline) -> None:
                print(f"Pipeline {pipeline.pipeline_id} starting")
    """

    async def on_pipeline_start(self, pipeline: Pipeline) -> None:
        """Hook called once immediately before the pipeline begins processing.

        Usage example::

            async def on_pipeline_start(self, pipeline: Pipeline) -> None:
                self._started_at = time.time()
        """

    async def on_pipeline_stop(self, pipeline: Pipeline) -> None:
        """Hook called once after the pipeline has stopped processing.

        Usage example::

            async def on_pipeline_stop(self, pipeline: Pipeline) -> None:
                print(f"Processed {self._count} frames")
        """

    def on_resource_update(self, snap: ResourceSnapshot) -> None:
        """Called by Pipeline each time ResourceMonitor produces a new snapshot.

        Usage example::

            def on_resource_update(self, snap: ResourceSnapshot) -> None:
                if snap.cpu_percent > 90:
                    self._alert()
        """

    def should_skip(self, seq: int) -> bool:
        """Return True to drop the message with this sequence number.

        The default implementation never skips. Override in
        ThrottleMiddleware to implement frame-skipping under load.

        Usage example::

            def should_skip(self, seq: int) -> bool:
                return self._skip_n > 0 and (seq % (self._skip_n + 1) != 0)
        """
        return False
