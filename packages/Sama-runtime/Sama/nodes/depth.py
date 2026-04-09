"""DepthNode — monocular depth estimation using MiDaS (or any depth IR).

Inherits from :class:`~Sama.nodes.infer.OVInferNode` to reuse the
compilation cache, hot-swap, and SharedCoreMiddleware integration.
Overrides :meth:`process` to populate ``msg.depth_map`` (a float32 numpy
array of shape ``(H, W)``) instead of ``msg.detections``.

The depth map is resized back to the original frame resolution and
normalised to ``[0, 1]`` (0 = near, 1 = far, convention may vary by model).

Usage example::

    from Sama.nodes.depth import DepthNode

    depth = DepthNode(task="depth-estimation", device="AUTO")
    pipeline = Pipeline(
        nodes=[cam, depth],
        middleware=[OMZResolver()],
    )
    pipeline.run()
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import numpy as np
import structlog
from numpy.typing import NDArray
from Sama_models.schemas import Message, ResourceBudget

from Sama.nodes.infer import OVInferNode, _letterbox

logger = structlog.get_logger()


class _NullPostprocessor:
    """Minimal stand-in postprocessor — DepthNode doesn't use detections."""

    def decode(
        self,
        raw_output: dict[str, NDArray[Any]],
        orig_shape: tuple[int, int],
    ) -> list[Any]:
        return []


class DepthNode(OVInferNode):
    """OVInferNode variant that outputs a depth map to ``msg.depth_map``.

    Shares all OVInferNode internals (cache, hot-swap, SharedCore) but
    overrides ``process()`` to extract the raw depth tensor and put it in
    ``msg.depth_map`` as a normalised ``float32`` array.

    Usage example::

        depth = DepthNode(model="path/to/midasnet.xml", device="CPU")
        pipeline = Pipeline(nodes=[cam, depth])
        pipeline.run()
    """

    name = "depth"

    def __init__(
        self,
        *,
        task: str | None = None,
        model: str | Path | None = None,
        device: str = "AUTO",
        precision: str = "INT8",
        budget: ResourceBudget | None = None,
    ) -> None:
        super().__init__(
            task=task,
            model=model,
            device=device,
            precision=precision,
            postprocessor=_NullPostprocessor(),  # type: ignore[arg-type]
            budget=budget,
        )

    async def process(self, msg: Message) -> Message | None:
        """Run depth inference and populate ``msg.depth_map``.

        Usage example::

            result = await depth.process(msg)
            print(result.depth_map.shape)  # (H, W)
        """
        if msg.frame is None:
            return msg

        if self._executor is None:
            return msg

        frame: NDArray[Any] = np.asarray(msg.frame)
        orig_shape: tuple[int, int] = (int(frame.shape[0]), int(frame.shape[1]))

        loop = asyncio.get_event_loop()
        depth_map = await loop.run_in_executor(
            self._executor, self._run_depth, frame, orig_shape
        )
        msg.depth_map = depth_map
        return msg

    # ------------------------------------------------------------------
    # private
    # ------------------------------------------------------------------

    def _run_depth(
        self, frame: NDArray[Any], orig_shape: tuple[int, int]
    ) -> NDArray[np.float32] | None:
        """Run OV inference and return a normalised depth map (float32, [0,1])."""
        import cv2  # noqa: PLC0415

        with self._lock:
            request = self._infer_request
            shape = self._input_shape
            compiled = self._compiled

        if request is None or compiled is None:
            return None

        _, _, target_h, target_w = shape
        padded, _scale, _pt, _pl = _letterbox(frame, target_h, target_w)

        rgb = padded[:, :, ::-1].astype(np.float32) / 255.0
        blob = rgb.transpose(2, 0, 1)[np.newaxis, ...]

        try:
            outputs = request.infer({0: blob})
        except Exception as exc:
            logger.error("depth_infer_error", node=self.name, exc_info=exc)
            return None

        # Grab first output tensor
        depth_raw: NDArray[Any] | None = None
        for out in compiled.outputs:
            depth_raw = outputs[out]
            break

        if depth_raw is None:
            return None

        # Collapse batch/channel dims to get a 2-D (H, W) depth map.
        # Real depth models (MiDaS) output [1, 1, H, W] or [1, H, W].
        # Test fixture outputs [1, 3, H, W] — average over channels.
        raw = depth_raw.squeeze()  # remove size-1 dims
        if raw.ndim == 3:
            # (C, H, W) or (H, W, C) — choose the dim with smallest size as C
            raw = (
                raw.mean(axis=0)
                if raw.shape[0] <= raw.shape[-1]
                else raw.mean(axis=-1)
            )
        depth = raw.astype(np.float32)

        # Normalise to [0, 1]
        d_min, d_max = float(depth.min()), float(depth.max())
        depth = (depth - d_min) / (d_max - d_min) if d_max > d_min else np.zeros_like(depth)

        # Resize back to original frame resolution
        orig_h, orig_w = orig_shape
        if depth.shape != (orig_h, orig_w):
            resized = cv2.resize(
                depth, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR
            )
            depth = resized.astype(np.float32)

        return depth
