"""OMZ person-detection-0202 postprocessor.

Intel's ``person-detection-0202`` IR outputs a single tensor named
``detection_out`` with shape ``[1, 1, N, 7]`` where each row is:

    ``[image_id, class_id, confidence, x1, y1, x2, y2]``

Coordinates are normalised to ``[0, 1]`` relative to the *input* image size.

Usage example::

    from Sama.postprocessors.omz_person_det import OMZPersonDetPostprocessor

    pp = OMZPersonDetPostprocessor(conf_threshold=0.5)
    detections = pp.decode(raw_output, orig_shape=(720, 1280))
"""

from __future__ import annotations

from typing import Any

import numpy as np
from Sama_models.schemas import Detection

from Sama.postprocessors.base import BasePostprocessor

_OUTPUT_NAMES = {"detection_out", "DetectionOutput", "boxes"}


class OMZPersonDetPostprocessor(BasePostprocessor):
    """Decode ``person-detection-0202`` / ``person-detection-0301`` IR output.

    Both models share the SSD-style ``DetectionOutput`` layer format:
    ``[1, 1, N, 7]`` with ``[image_id, class_id, conf, x1, y1, x2, y2]``
    where coordinates are normalised to the input tensor dimensions.

    Usage example::

        pp = OMZPersonDetPostprocessor(conf_threshold=0.5)
        dets = pp.decode(raw_output, orig_shape=(480, 640))
    """

    def __init__(self, conf_threshold: float = 0.5) -> None:
        self._conf_threshold = conf_threshold

    def decode(
        self,
        raw_output: dict[str, np.ndarray[Any, Any]],
        orig_shape: tuple[int, int],
    ) -> list[Detection]:
        """Decode SSD-style detection output.

        Args:
            raw_output:  Dict mapping layer name → tensor.
                         Looks for ``detection_out``, ``DetectionOutput``,
                         or ``boxes``; falls back to the first tensor.
            orig_shape:  ``(H, W)`` of the original frame.

        Returns:
            List of :class:`~Sama_models.schemas.Detection` objects for
            detected persons above the confidence threshold.
        """
        tensor: np.ndarray[Any, Any] | None = None
        for name in _OUTPUT_NAMES:
            if name in raw_output:
                tensor = raw_output[name]
                break
        if tensor is None and raw_output:
            tensor = next(iter(raw_output.values()))
        if tensor is None:
            return []

        # Normalise shape to (N, 7)
        data = tensor.reshape(-1, 7)
        orig_h, orig_w = orig_shape

        detections: list[Detection] = []
        for row in data:
            conf = float(row[2])
            if conf < self._conf_threshold:
                continue
            x1 = float(row[3]) * orig_w
            y1 = float(row[4]) * orig_h
            x2 = float(row[5]) * orig_w
            y2 = float(row[6]) * orig_h
            # Clamp
            x1 = max(0.0, min(x1, float(orig_w)))
            y1 = max(0.0, min(y1, float(orig_h)))
            x2 = max(0.0, min(x2, float(orig_w)))
            y2 = max(0.0, min(y2, float(orig_h)))
            if x2 <= x1 or y2 <= y1:
                continue
            detections.append(
                Detection(
                    bbox=(x1, y1, x2, y2),
                    confidence=conf,
                    class_name="person",
                    class_id=1,
                )
            )

        return detections
