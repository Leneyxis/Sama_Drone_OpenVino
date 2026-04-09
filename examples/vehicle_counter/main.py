"""Vehicle counter — count unique tracked vehicles across frames.

Demonstrates a custom preset registered via ``@Drone.register_preset``,
a custom ``CounterNode``, and the TrackerNode stable-ID guarantee.

Usage::

    python examples/vehicle_counter/main.py --source traffic.mp4
    python examples/vehicle_counter/main.py --source rtsp://cam/stream
"""

from __future__ import annotations

import argparse

from Sama.high_level.drone import Drone
from Sama.high_level.config import PipelineConfig
from Sama.middleware.throttle import ThrottleMiddleware
from Sama.nodes.base import BaseNode
from Sama.nodes.camera import CameraNode
from Sama.nodes.filter import FilterNode
from Sama.nodes.infer import OVInferNode
from Sama.nodes.tracker import TrackerNode
from Sama.omz.resolver import OMZResolver
from Sama.postprocessors.omz_person_det import OMZPersonDetPostprocessor
from Sama_models.schemas import Message, ResourceBudget


# ---------------------------------------------------------------------------
# Custom CounterNode
# ---------------------------------------------------------------------------


class CounterNode(BaseNode):
    """Accumulate unique track IDs and print a running total.

    Usage example::

        counter = CounterNode()
        pipeline = Pipeline(nodes=[cam, infer, tracker, counter])
    """

    name = "counter"

    def __init__(self) -> None:
        self._seen_ids: set[int] = set()

    async def process(self, msg: Message) -> Message | None:
        for track in msg.tracks:
            self._seen_ids.add(track.track_id)
        print(
            f"\rFrame {msg.seq:6d}  "
            f"current={len(msg.tracks):3d}  "
            f"total_unique={len(self._seen_ids):4d}",
            end="",
            flush=True,
        )
        return msg

    @property
    def unique_count(self) -> int:
        return len(self._seen_ids)


# ---------------------------------------------------------------------------
# Custom preset
# ---------------------------------------------------------------------------


@Drone.register_preset("count-vehicles")
def _count_vehicles_preset(cfg: PipelineConfig):
    cam = CameraNode(cfg.camera_source, target_fps=cfg.camera_fps)
    infer = OVInferNode(
        task=cfg.extra.get("model", "vehicle-detection"),
        device=cfg.device,
        precision=cfg.precision,
        postprocessor=OMZPersonDetPostprocessor(),
        budget=ResourceBudget(
            max_memory_mb=cfg.max_memory_mb,
            max_gflops=cfg.max_gflops,
            max_cpu_percent=cfg.max_cpu_percent,
        ),
    )
    filt = FilterNode(min_confidence=cfg.confidence)
    tracker = TrackerNode()
    counter = CounterNode()
    middleware = [OMZResolver(), ThrottleMiddleware(cpu_high=cfg.max_cpu_percent)]
    return [cam, infer, filt, tracker, counter], middleware


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(source: int | str) -> None:
    drone = Drone.connect(source, fps=25.0)

    pipeline = (
        drone.pipeline("count-vehicles")
        .max_memory_mb(2048)
        .confidence(0.5)
        .build()
    )

    # Attach camera to pipeline for EOF stop
    for node in pipeline.nodes:
        if hasattr(node, "attach_pipeline"):
            node.attach_pipeline(pipeline)

    import asyncio  # noqa: PLC0415

    asyncio.run(pipeline.run_async())

    # Print final count
    counter_nodes = [n for n in pipeline.nodes if isinstance(n, CounterNode)]
    if counter_nodes:
        print(f"\nTotal unique vehicles counted: {counter_nodes[0].unique_count}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Vehicle counter demo")
    parser.add_argument("--source", default=0, help="Camera source (index or path)")
    args = parser.parse_args()
    src = int(args.source) if str(args.source).isdigit() else args.source
    main(src)
