"""CameraNode — OpenCV-based video source for the Sama pipeline.

Accepts a device index (``int``), a file path, or an RTSP/HTTP URL.
Emits one :class:`~Sama_models.schemas.Message` per frame with
``msg.frame`` set to the captured BGR numpy array and ``msg.timestamp``
set to the capture time.

When the source is exhausted (e.g. end of a video file) or an I/O error
occurs, the node calls ``pipeline.stop()`` and returns ``None`` for that
message so the pipeline shuts down gracefully.

Usage example::

    from Sama.nodes.camera import CameraNode
    from Sama.pipeline.pipeline import Pipeline

    cam = CameraNode(0, target_fps=30.0)
    cam.attach_pipeline(pipeline)
    pipeline = Pipeline(nodes=[cam, infer_node])
    pipeline.run()
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import structlog
from Sama_models.schemas import Message

from Sama.nodes.base import BaseNode

if TYPE_CHECKING:
    from Sama.pipeline.pipeline import Pipeline

logger = structlog.get_logger()


class CameraNode(BaseNode):
    """Source node that captures frames from a camera or video file.

    This must be the **first** node in the pipeline.  Pass the ``Pipeline``
    instance to :meth:`attach_pipeline` before calling ``run()``.

    Usage example::

        cam = CameraNode("rtsp://192.168.1.1/stream", target_fps=15.0)
        cam.attach_pipeline(pipeline)
        pipeline = Pipeline(nodes=[cam, infer_node])
        pipeline.run()
    """

    name = "camera"

    def __init__(
        self,
        source: int | str | Path,
        *,
        target_fps: float = 30.0,
    ) -> None:
        self.source = int(source) if isinstance(source, int) else str(source)
        self.target_fps = max(0.1, target_fps)
        self._frame_interval = 1.0 / self.target_fps

        self._cap: Any = None
        self._pipeline: Pipeline | None = None
        self._last_frame_time = 0.0

    def attach_pipeline(self, pipeline: Pipeline) -> None:
        """Register the owning pipeline so CameraNode can call ``stop()``.

        Usage example::

            cam.attach_pipeline(pipeline)
        """
        self._pipeline = pipeline

    async def setup(self) -> None:
        """Open the video capture device or file."""
        import cv2  # noqa: PLC0415

        self._cap = cv2.VideoCapture(self.source)
        if not self._cap.isOpened():
            raise RuntimeError(
                f"CameraNode: cannot open source {self.source!r}"
            )
        logger.info(
            "camera_opened",
            source=self.source,
            target_fps=self.target_fps,
        )

    async def teardown(self) -> None:
        """Release the capture device."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    async def process(self, msg: Message) -> Message | None:
        """Capture one frame and populate ``msg.frame``.

        Applies frame-rate throttling when the source produces frames faster
        than ``target_fps``.  Returns ``None`` and stops the pipeline on
        end-of-file or capture failure.
        """
        # Throttle to target_fps
        now = time.monotonic()
        sleep_for = self._frame_interval - (now - self._last_frame_time)
        if sleep_for > 0:
            await asyncio.sleep(sleep_for)

        if self._cap is None:
            return None

        loop = asyncio.get_event_loop()
        ret, frame = await loop.run_in_executor(None, self._cap.read)

        if not ret or frame is None:
            logger.info("camera_eof", source=self.source)
            if self._pipeline is not None:
                self._pipeline.stop()
            return None

        self._last_frame_time = time.monotonic()
        msg.frame = frame
        msg.timestamp = time.time()
        return msg
