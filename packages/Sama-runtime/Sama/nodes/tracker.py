"""TrackerNode — IoU-based multi-object tracker with stable cross-frame IDs.

Converts ``msg.detections`` into ``msg.tracks`` using a greedy IoU matching
algorithm (comparable to SORT/ByteTrack in spirit).

Algorithm per frame
-------------------
1. Compute IoU matrix between all active tracks and new detections.
2. Greedily assign each track to its best-matching detection (IoU ≥ threshold).
3. Unmatched detections → new tracks with fresh IDs.
4. Unmatched tracks → increment their ``lost`` counter.
5. Tracks with ``lost > max_lost`` are removed.

This intentionally avoids the ByteTrack dependency to keep Sama-runtime
lean.  Swap it for the real ByteTrack library when higher accuracy is needed.

Usage example::

    from Sama.nodes.tracker import TrackerNode

    tracker = TrackerNode(max_lost=5, min_iou=0.3)
    pipeline = Pipeline(nodes=[cam, infer, tracker, filter_node])
"""

from __future__ import annotations

import numpy as np
from Sama_models.schemas import Detection, Message, Track

from Sama.nodes.base import BaseNode


def _iou(box_a: tuple[float, float, float, float],
         box_b: tuple[float, float, float, float]) -> float:
    """Intersection-over-Union for two ``(x1, y1, x2, y2)`` boxes."""
    xa1, ya1, xa2, ya2 = box_a
    xb1, yb1, xb2, yb2 = box_b

    inter_x1 = max(xa1, xb1)
    inter_y1 = max(ya1, yb1)
    inter_x2 = min(xa2, xb2)
    inter_y2 = min(ya2, yb2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = max(0.0, xa2 - xa1) * max(0.0, ya2 - ya1)
    area_b = max(0.0, xb2 - xb1) * max(0.0, yb2 - yb1)
    union_area = area_a + area_b - inter_area
    if union_area <= 0:
        return 0.0
    return inter_area / union_area


class _TrackState:
    """Internal bookkeeping for one tracked object."""

    __slots__ = ("track_id", "bbox", "class_name", "class_id", "confidence", "age", "lost")

    def __init__(
        self,
        track_id: int,
        det: Detection,
    ) -> None:
        self.track_id = track_id
        self.bbox = det.bbox
        self.class_name = det.class_name
        self.class_id = det.class_id
        self.confidence = det.confidence
        self.age = 1
        self.lost = 0

    def to_track(self) -> Track:
        return Track(
            track_id=self.track_id,
            bbox=self.bbox,
            confidence=self.confidence,
            class_name=self.class_name,
            class_id=self.class_id,
            age=self.age,
        )


class TrackerNode(BaseNode):
    """Multi-object tracker that assigns stable IDs across frames.

    Usage example::

        tracker = TrackerNode(max_lost=5, min_iou=0.3)
        pipeline = Pipeline(nodes=[cam, infer, tracker])
        pipeline.run()
    """

    name = "tracker"

    def __init__(self, *, max_lost: int = 5, min_iou: float = 0.3) -> None:
        self._max_lost = max_lost
        self._min_iou = min_iou
        self._next_id = 1
        self._active: list[_TrackState] = []

    async def process(self, msg: Message) -> Message | None:
        """Match detections to existing tracks, update IDs, return msg.tracks.

        Usage example::

            result = await tracker.process(msg)
            print(result.tracks)
        """
        detections = msg.detections

        if not self._active:
            # Cold start — create one track per detection
            for det in detections:
                self._active.append(_TrackState(self._next_id, det))
                self._next_id += 1
            msg.tracks = [t.to_track() for t in self._active]
            return msg

        if not detections:
            # No detections — age out all active tracks
            for t in self._active:
                t.lost += 1
            self._active = [t for t in self._active if t.lost <= self._max_lost]
            msg.tracks = []
            return msg

        # Build IoU matrix: (num_tracks × num_detections)
        iou_matrix = np.zeros((len(self._active), len(detections)), dtype=np.float32)
        for i, track in enumerate(self._active):
            for j, det in enumerate(detections):
                iou_matrix[i, j] = _iou(track.bbox, det.bbox)

        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()

        # Greedy assignment: sort potential matches by IoU descending
        pairs = sorted(
            [(iou_matrix[i, j], i, j)
             for i in range(len(self._active))
             for j in range(len(detections))],
            reverse=True,
        )
        for iou_val, ti, di in pairs:
            if iou_val < self._min_iou:
                break
            if ti in matched_tracks or di in matched_dets:
                continue
            # Update existing track
            det = detections[di]
            t = self._active[ti]
            t.bbox = det.bbox
            t.confidence = det.confidence
            t.age += 1
            t.lost = 0
            matched_tracks.add(ti)
            matched_dets.add(di)

        # Age unmatched tracks
        for ti, track in enumerate(self._active):
            if ti not in matched_tracks:
                track.lost += 1

        # Spawn new tracks for unmatched detections
        for di, det in enumerate(detections):
            if di not in matched_dets:
                self._active.append(_TrackState(self._next_id, det))
                self._next_id += 1

        # Evict stale tracks
        self._active = [t for t in self._active if t.lost <= self._max_lost]

        msg.tracks = [t.to_track() for t in self._active]
        return msg
