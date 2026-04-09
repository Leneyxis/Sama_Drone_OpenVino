"""FilterNode — filter detections by class name and confidence threshold.

Returns ``None`` (drops the message) when no detections survive the filter,
so downstream nodes only see frames with relevant content.

Usage example::

    from Sama.nodes.filter import FilterNode

    # Keep only high-confidence persons and cars; drop empty frames
    filt = FilterNode(class_names=["person", "car"], min_confidence=0.5)
    pipeline = Pipeline(nodes=[cam, infer, filt, tracker])
    pipeline.run()
"""

from __future__ import annotations

from Sama_models.schemas import Message

from Sama.nodes.base import BaseNode


class FilterNode(BaseNode):
    """Filter ``msg.detections`` by class name and/or minimum confidence.

    When the filtered list is empty:

    - ``drop_if_empty=True`` (default): returns ``None`` — the message is
      dropped and downstream nodes do not run for this frame.
    - ``drop_if_empty=False``: passes the message through with an empty
      detections list.

    Usage example::

        # Only person detections, threshold 60 %, drop on empty frames
        filt = FilterNode(class_names=["person"], min_confidence=0.6)

        # Allow all classes but require confidence > 0.4, never drop
        filt = FilterNode(min_confidence=0.4, drop_if_empty=False)
    """

    name = "filter"

    def __init__(
        self,
        class_names: list[str] | None = None,
        min_confidence: float = 0.0,
        *,
        drop_if_empty: bool = True,
    ) -> None:
        self._class_names: frozenset[str] | None = (
            frozenset(class_names) if class_names else None
        )
        self._min_confidence = min_confidence
        self._drop_if_empty = drop_if_empty

    async def process(self, msg: Message) -> Message | None:
        """Filter detections and optionally drop the message when none match.

        Usage example::

            result = await filt.process(msg)
            # result is None if no detections matched
        """
        kept = msg.detections

        if self._class_names is not None:
            kept = [d for d in kept if d.class_name in self._class_names]

        if self._min_confidence > 0.0:
            kept = [d for d in kept if d.confidence >= self._min_confidence]

        if not kept and self._drop_if_empty:
            return None

        msg.detections = kept
        return msg
