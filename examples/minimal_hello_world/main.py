"""Minimal Sama hello-world — detect persons in ~10 lines.

Replace ``0`` with your camera index, a file path, or an RTSP URL.

Usage::

    python examples/minimal_hello_world/main.py
    python examples/minimal_hello_world/main.py --source rtsp://192.168.1.1/stream
"""

from __future__ import annotations

import argparse

from Sama.high_level.drone import Drone


def main(source: int | str = 0) -> None:
    drone = Drone.connect(source)

    (
        drone.pipeline("detect-people")
        .max_memory_mb(1024)
        .confidence(0.5)
        .on_detection(lambda dets, msg: print(f"Frame {msg.seq}: {len(dets)} person(s)"))
        .run()
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sama minimal hello world")
    parser.add_argument("--source", default=0, help="Camera index, file path, or RTSP URL")
    args = parser.parse_args()
    source = int(args.source) if str(args.source).isdigit() else args.source
    main(source)
