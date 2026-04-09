"""YOLOv8 postprocessor — NMS + bbox decode for YOLOv8 OpenVINO IR output.

YOLOv8 IR output layout:
  Single tensor, shape ``[1, 4 + num_classes, num_anchors]``
  - Rows 0-3: ``cx, cy, w, h`` normalised to *input* image size.
  - Rows 4+:  per-class confidence scores.

Usage example::

    from Sama.postprocessors.yolov8 import YOLOv8Postprocessor

    pp = YOLOv8Postprocessor(
        conf_threshold=0.25,
        iou_threshold=0.45,
        class_names=["person", "car", "bicycle"],
    )
    detections = pp.decode(raw_output, orig_shape=(720, 1280))
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from Sama_models.schemas import Detection

from Sama.postprocessors.base import BasePostprocessor

_COCO_NAMES: list[str] = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag",
    "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon",
    "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot",
    "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
    "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
]


def _nms(
    boxes: NDArray[Any],
    scores: NDArray[Any],
    iou_threshold: float,
) -> list[int]:
    """CPU-only greedy NMS.  Returns kept indices."""
    if len(boxes) == 0:
        return []

    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    kept: list[int] = []

    while order.size > 0:
        i = int(order[0])
        kept.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[rest] - inter
        iou = inter / np.where(union > 0, union, 1e-9)
        order = rest[iou <= iou_threshold]

    return kept


class YOLOv8Postprocessor(BasePostprocessor):
    """Decode YOLOv8 OpenVINO IR output into Detection objects.

    Usage example::

        pp = YOLOv8Postprocessor(conf_threshold=0.25)
        dets = pp.decode(raw_output, orig_shape=(480, 640))
    """

    def __init__(
        self,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        class_names: list[str] | None = None,
    ) -> None:
        self._conf_threshold = conf_threshold
        self._iou_threshold = iou_threshold
        self._class_names = class_names or _COCO_NAMES

    def decode(
        self,
        raw_output: dict[str, NDArray[Any]],
        orig_shape: tuple[int, int],
    ) -> list[Detection]:
        """Decode raw YOLOv8 IR output.

        Args:
            raw_output:   Dict from output layer name → tensor.
                          Expects a single tensor of shape
                          ``[1, 4+C, N]`` or ``[4+C, N]``.
            orig_shape:   ``(H, W)`` of the original frame (before letterbox).

        Returns:
            List of :class:`~Sama_models.schemas.Detection` objects.
        """
        if not raw_output:
            return []

        tensor = next(iter(raw_output.values()))

        # Normalise to [4+C, N]
        if tensor.ndim == 3:
            tensor = tensor[0]
        if tensor.ndim != 2:
            return []

        num_rows, num_anchors = tensor.shape
        if num_rows < 5:
            return []

        # [4+C, N] → [N, 4+C] for easier indexing
        data = tensor.T  # (N, 4+C)

        bboxes_cxywh = data[:, :4]  # cx, cy, w, h (input-image coords)
        class_scores = data[:, 4:]  # (N, C)

        class_ids = np.argmax(class_scores, axis=1)
        confidences = class_scores[np.arange(num_anchors), class_ids]

        mask = confidences >= self._conf_threshold
        if not np.any(mask):
            return []

        bboxes_cxywh = bboxes_cxywh[mask]
        class_ids = class_ids[mask]
        confidences = confidences[mask]

        # cx, cy, w, h → x1, y1, x2, y2  (still in input-image coords)
        cx, cy, w, h = (
            bboxes_cxywh[:, 0],
            bboxes_cxywh[:, 1],
            bboxes_cxywh[:, 2],
            bboxes_cxywh[:, 3],
        )
        x1 = cx - w / 2
        y1 = cy - h / 2
        x2 = cx + w / 2
        y2 = cy + h / 2
        boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1)

        kept = _nms(boxes_xyxy, confidences, self._iou_threshold)
        orig_h, orig_w = orig_shape

        detections: list[Detection] = []
        for idx in kept:
            cid = int(class_ids[idx])
            name = (
                self._class_names[cid]
                if cid < len(self._class_names)
                else str(cid)
            )
            # Scale bbox from input-image coords to orig-image coords
            # (approximate: assumes letterbox scale is already embedded)
            bx1, by1, bx2, by2 = (
                float(x1[idx]),
                float(y1[idx]),
                float(x2[idx]),
                float(y2[idx]),
            )
            # Clamp to orig image bounds
            bx1 = max(0.0, min(bx1, float(orig_w)))
            by1 = max(0.0, min(by1, float(orig_h)))
            bx2 = max(0.0, min(bx2, float(orig_w)))
            by2 = max(0.0, min(by2, float(orig_h)))
            detections.append(
                Detection(
                    bbox=(bx1, by1, bx2, by2),
                    confidence=float(confidences[idx]),
                    class_name=name,
                    class_id=cid,
                )
            )

        return detections
