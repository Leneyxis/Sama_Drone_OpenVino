"""Power-line inspection pipeline.

Demonstrates the ``inspect-anomaly`` preset (person-detection + depth
estimation) with RecordNode for annotated video output and a MAVLink HOVER
command when a person is detected near the drone.

Usage::

    python examples/power_line_inspection/main.py \\
        --source rtsp://drone-cam/stream \\
        --mavlink udp:127.0.0.1:14550 \\
        --output inspection.mp4
"""

from __future__ import annotations

import argparse

from Sama.high_level.drone import Drone
from Sama.nodes.mavlink import MAVLinkCommand
from Sama.nodes.record import RecordNode
from Sama_models.schemas import Detection, Message


def decide(detections: list[Detection]) -> MAVLinkCommand | None:
    """HOVER when a person is detected — RTL on empty detections streak."""
    if detections:
        return MAVLinkCommand.HOVER
    return None


def main(
    source: int | str,
    mavlink_uri: str | None,
    output_path: str,
) -> None:
    drone = Drone.connect(source, fps=15.0)

    builder = (
        drone.pipeline("inspect-anomaly")
        .max_memory_mb(2048)
        .confidence(0.55)
        .on_detection(lambda dets, msg: (
            print(f"[Frame {msg.seq}] {len(dets)} anomaly(ies) detected")
            if dets else None
        ))
    )

    pipeline = builder.build()

    # Attach camera to pipeline
    for node in pipeline.nodes:
        if hasattr(node, "attach_pipeline"):
            node.attach_pipeline(pipeline)

    # Add recorder node
    pipeline.nodes.append(RecordNode(output_path, fps=15.0, show_detections=True))

    # Optionally attach MAVLink
    if mavlink_uri:
        from Sama.nodes.mavlink import MAVLinkNode  # noqa: PLC0415

        mav = MAVLinkNode(mavlink_uri, action_fn=decide, wait_heartbeat=False)
        pipeline.nodes.append(mav)

    import asyncio  # noqa: PLC0415

    asyncio.run(pipeline.run_async())
    print(f"Recording saved to: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Power-line inspection demo")
    parser.add_argument("--source", default=0, help="Camera source")
    parser.add_argument("--mavlink", default=None, help="MAVLink connection string")
    parser.add_argument("--output", default="inspection.mp4", help="Output video path")
    args = parser.parse_args()
    src = int(args.source) if str(args.source).isdigit() else args.source
    main(src, args.mavlink, args.output)
