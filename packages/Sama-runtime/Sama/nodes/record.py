"""RecordNode — write an annotated video with detection and track overlays.

Frames are written using OpenCV ``VideoWriter``.  On the first frame the
writer is opened automatically.  The output codec defaults to ``mp4v``
(compatible with ``.mp4`` containers).

Usage example::

    from Sama.nodes.record import RecordNode

    recorder = RecordNode(
        output_path="output/annotated.mp4",
        fps=30.0,
        show_detections=True,
        show_tracks=True,
    )
    pipeline = Pipeline(nodes=[cam, infer, recorder])
    pipeline.run()
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import structlog
from numpy.typing import NDArray
from Sama_models.schemas import Message, ResourceSnapshot

from Sama.nodes.base import BaseNode

logger = structlog.get_logger()

# Colour palette for bounding boxes (BGR)
_DETECTION_COLOUR = (0, 255, 0)
_TRACK_COLOUR = (255, 128, 0)
_FONT = 0  # cv2.FONT_HERSHEY_SIMPLEX
_FONT_SCALE = 0.5
_THICKNESS = 2


class RecordNode(BaseNode):
    """Annotate frames with detection/track overlays and write to a video file.

    The ``ResourceSnapshot`` overlay (optional) prints CPU %, memory, and
    temperature in the top-left corner of each frame.

    Usage example::

        recorder = RecordNode("out.mp4", fps=25.0, show_resources=True)
        pipeline = Pipeline(nodes=[cam, infer, recorder])
    """

    name = "record"

    def __init__(
        self,
        output_path: str | Path,
        *,
        fps: float = 30.0,
        codec: str = "mp4v",
        show_detections: bool = True,
        show_tracks: bool = True,
        show_resources: bool = False,
    ) -> None:
        self._output_path = Path(output_path)
        self._fps = fps
        self._codec = codec
        self._show_detections = show_detections
        self._show_tracks = show_tracks
        self._show_resources = show_resources

        self._writer: Any = None
        self._last_snapshot: ResourceSnapshot | None = None

    # ------------------------------------------------------------------
    # ResourceSnapshot side-channel (optional, call from middleware)
    # ------------------------------------------------------------------

    def update_snapshot(self, snap: ResourceSnapshot) -> None:
        """Accept a ResourceSnapshot for overlay display.

        Usage example::

            recorder.update_snapshot(pipeline.resources.snapshot)
        """
        self._last_snapshot = snap

    # ------------------------------------------------------------------
    # lifecycle
    # ------------------------------------------------------------------

    async def teardown(self) -> None:
        """Flush and close the video writer."""
        if self._writer is not None:
            self._writer.release()
            self._writer = None
            logger.info("record_closed", path=str(self._output_path))

    # ------------------------------------------------------------------
    # process
    # ------------------------------------------------------------------

    async def process(self, msg: Message) -> Message | None:
        """Annotate and write one frame.

        Returns the original *msg* unchanged so downstream nodes still
        receive the unmodified frame.
        """
        if msg.frame is None:
            return msg

        import cv2  # noqa: PLC0415

        canvas = msg.frame.copy()

        if self._show_detections:
            canvas = _draw_detections(canvas, msg.detections)

        if self._show_tracks:
            canvas = _draw_tracks(canvas, msg.tracks)

        if self._show_resources and self._last_snapshot is not None:
            canvas = _draw_resources(canvas, self._last_snapshot)

        if self._writer is None:
            self._output_path.parent.mkdir(parents=True, exist_ok=True)
            h, w = canvas.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*self._codec)  # type: ignore[attr-defined]
            self._writer = cv2.VideoWriter(
                str(self._output_path), fourcc, self._fps, (w, h)
            )
            logger.info(
                "record_opened",
                path=str(self._output_path),
                size=(w, h),
                fps=self._fps,
            )

        self._writer.write(canvas)
        return msg


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------


def _draw_detections(frame: NDArray[Any], detections: list[Any]) -> NDArray[Any]:
    import cv2  # noqa: PLC0415

    for det in detections:
        x1, y1, x2, y2 = (int(v) for v in det.bbox)
        cv2.rectangle(frame, (x1, y1), (x2, y2), _DETECTION_COLOUR, _THICKNESS)
        label = f"{det.class_name} {det.confidence:.2f}"
        cv2.putText(
            frame, label, (x1, max(y1 - 6, 0)),
            _FONT, _FONT_SCALE, _DETECTION_COLOUR, 1, cv2.LINE_AA,
        )
    return frame


def _draw_tracks(frame: NDArray[Any], tracks: list[Any]) -> NDArray[Any]:
    import cv2  # noqa: PLC0415

    for tr in tracks:
        x1, y1, x2, y2 = (int(v) for v in tr.bbox)
        cv2.rectangle(frame, (x1, y1), (x2, y2), _TRACK_COLOUR, _THICKNESS)
        label = f"#{tr.track_id} {tr.class_name}"
        cv2.putText(
            frame, label, (x1, max(y1 - 6, 0)),
            _FONT, _FONT_SCALE, _TRACK_COLOUR, 1, cv2.LINE_AA,
        )
    return frame


def _draw_resources(frame: NDArray[Any], snap: ResourceSnapshot) -> NDArray[Any]:
    import cv2  # noqa: PLC0415

    lines = [
        f"CPU {snap.cpu_percent:.1f}%",
        f"Mem {snap.memory_used_mb:.0f}MB",
        f"Temp {snap.temperature_c:.1f}C",
        f"Bat {snap.battery_percent:.0f}%",
    ]
    y = 20
    for line in lines:
        cv2.putText(
            frame, line, (8, y),
            _FONT, _FONT_SCALE, (0, 200, 255), 1, cv2.LINE_AA,
        )
        y += 18
    return frame
