"""PipelineBuilder — fluent API for assembling a pipeline from a preset.

Usage example::

    drone = Drone.connect(0)
    (
        drone.pipeline("detect-people")
        .max_memory_mb(1024)
        .confidence(0.65)
        .on_detection(lambda dets, msg: print(len(dets), "persons"))
        .run()
    )
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import TYPE_CHECKING

from Sama_models.schemas import Detection, Message

from Sama.high_level.config import PipelineConfig
from Sama.nodes.base import BaseNode

if TYPE_CHECKING:
    from Sama.high_level.drone import Drone
    from Sama.pipeline.pipeline import Pipeline


class _DetectionCallbackNode(BaseNode):
    """Thin node that calls user-supplied detection callbacks."""

    name = "detection-cb"

    def __init__(self, callbacks: list[Callable[[list[Detection], Message], None]]) -> None:
        self._callbacks = callbacks

    async def process(self, msg: Message) -> Message | None:
        for cb in self._callbacks:
            cb(msg.detections, msg)
        return msg


class _FrameCallbackNode(BaseNode):
    """Thin node that calls user-supplied per-frame callbacks."""

    name = "frame-cb"

    def __init__(self, callbacks: list[Callable[[Message], None]]) -> None:
        self._callbacks = callbacks

    async def process(self, msg: Message) -> Message | None:
        for cb in self._callbacks:
            cb(msg)
        return msg


class PipelineBuilder:
    """Fluent builder that materialises a :class:`~Sama.pipeline.pipeline.Pipeline`.

    Obtain an instance via :meth:`Drone.pipeline`::

        builder = drone.pipeline("detect-people")

    Chain configuration methods and finish with :meth:`run` or :meth:`run_async`::

        builder.max_memory_mb(512).confidence(0.7).run()
    """

    def __init__(self, drone: Drone, preset_name: str) -> None:
        self._drone = drone
        self._preset_name = preset_name
        self._config: PipelineConfig = PipelineConfig(
            camera_source=drone.uri,
            camera_fps=getattr(drone, "fps", 30.0),
        )
        self._detection_cbs: list[Callable[[list[Detection], Message], None]] = []
        self._frame_cbs: list[Callable[[Message], None]] = []

    # ------------------------------------------------------------------
    # fluent setters
    # ------------------------------------------------------------------

    def max_memory_mb(self, n: float) -> PipelineBuilder:
        """Set the RSS memory budget in megabytes.

        Usage example::

            builder.max_memory_mb(1024)
        """
        self._config.max_memory_mb = n
        return self

    def max_cpu_percent(self, n: float) -> PipelineBuilder:
        """Set the CPU % ceiling for ThrottleMiddleware.

        Usage example::

            builder.max_cpu_percent(70)
        """
        self._config.max_cpu_percent = n
        return self

    def with_model(self, path_or_task: str) -> PipelineBuilder:
        """Override the model path or OMZ task name used by the preset.

        Usage example::

            builder.with_model("person-detection")
        """
        self._config.extra["model"] = path_or_task
        return self

    def confidence(self, threshold: float) -> PipelineBuilder:
        """Set the minimum detection confidence (passed to FilterNode).

        Usage example::

            builder.confidence(0.6)
        """
        self._config.confidence = threshold
        return self

    def device(self, device_str: str) -> PipelineBuilder:
        """Set the OpenVINO inference device.

        Usage example::

            builder.device("CPU")
        """
        self._config.device = device_str
        return self

    def on_detection(
        self,
        fn: Callable[[list[Detection], Message], None],
    ) -> PipelineBuilder:
        """Register a callback invoked for every frame with detections.

        Usage example::

            builder.on_detection(lambda dets, msg: print(dets))
        """
        self._detection_cbs.append(fn)
        return self

    def on_frame(self, fn: Callable[[Message], None]) -> PipelineBuilder:
        """Register a callback invoked for every frame that passes filters.

        Usage example::

            builder.on_frame(lambda msg: print(msg.seq))
        """
        self._frame_cbs.append(fn)
        return self

    # ------------------------------------------------------------------
    # build / run
    # ------------------------------------------------------------------

    def build(self) -> Pipeline:
        """Materialise the :class:`~Sama.pipeline.pipeline.Pipeline`.

        Usage example::

            pipeline = builder.build()
            pipeline.run()
        """
        from Sama.high_level.drone import _PRESET_REGISTRY  # noqa: PLC0415

        if self._preset_name not in _PRESET_REGISTRY:
            known = ", ".join(sorted(_PRESET_REGISTRY))
            raise ValueError(
                f"Unknown preset {self._preset_name!r}.  Known presets: {known}"
            )

        preset_fn = _PRESET_REGISTRY[self._preset_name]
        nodes, middleware = preset_fn(self._config)

        if self._detection_cbs:
            nodes.append(_DetectionCallbackNode(self._detection_cbs))
        if self._frame_cbs:
            nodes.append(_FrameCallbackNode(self._frame_cbs))

        from Sama.pipeline.pipeline import Pipeline  # noqa: PLC0415

        return Pipeline(nodes=nodes, middleware=middleware)

    def run(self) -> None:
        """Build and run the pipeline synchronously (blocks until stopped).

        Usage example::

            drone.pipeline("detect-people").confidence(0.6).run()
        """
        asyncio.run(self.run_async())

    async def run_async(self) -> None:
        """Build and run the pipeline asynchronously.

        Usage example::

            await drone.pipeline("detect-people").run_async()
        """
        pipeline = self.build()
        await pipeline.run_async()
