"""Drone — entry point for the high-level Sama SDK.

Usage example::

    from Sama.high_level.drone import Drone

    drone = Drone.connect(0)               # webcam
    drone = Drone.connect("rtsp://...")    # IP camera
    drone = Drone.connect("/path/to.mp4") # recorded footage

    drone.pipeline("detect-people").confidence(0.6).run()
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from Sama.high_level.builder import PipelineBuilder
from Sama.high_level.config import PipelineConfig

# ---------------------------------------------------------------------------
# Global preset registry
# ---------------------------------------------------------------------------

PresetFn = Callable[[PipelineConfig], tuple[list[Any], list[Any]]]

_PRESET_REGISTRY: dict[str, PresetFn] = {}


def _register(name: str, fn: PresetFn) -> None:
    _PRESET_REGISTRY[name] = fn


# ---------------------------------------------------------------------------
# Drone class
# ---------------------------------------------------------------------------


class Drone:
    """Represents a drone (or camera source) and is the main SDK entry point.

    Usage example::

        drone = Drone.connect(0)
        drone.pipeline("detect-people").run()
    """

    def __init__(self, uri: int | str, *, fps: float = 30.0) -> None:
        self.uri = uri
        self.fps = fps

    @classmethod
    def connect(
        cls,
        uri: int | str,
        *,
        fps: float = 30.0,
    ) -> Drone:
        """Create a Drone object from a camera URI.

        Parameters
        ----------
        uri:
            Device index (``int``), file path, or RTSP/HTTP stream URL.
        fps:
            Target capture frame rate passed to CameraNode.

        Usage example::

            drone = Drone.connect("rtsp://192.168.1.1/stream", fps=15)
        """
        return cls(uri=uri, fps=fps)

    def pipeline(self, preset: str) -> PipelineBuilder:
        """Start building a pipeline from a named preset.

        Parameters
        ----------
        preset:
            Name of a registered preset (``'detect-people'``, etc.).

        Usage example::

            builder = drone.pipeline("track-people")
        """
        return PipelineBuilder(self, preset)

    @staticmethod
    def register_preset(name: str) -> Callable[[PresetFn], PresetFn]:
        """Decorator to register a custom preset under ``name``.

        The decorated function receives a :class:`~Sama.high_level.config.PipelineConfig`
        and must return ``(nodes: list, middleware: list)``.

        Usage example::

            @Drone.register_preset("my-pipeline")
            def my_pipeline(cfg):
                return [CameraNode(cfg.camera_source), MyNode()], []

            drone.pipeline("my-pipeline").run()
        """

        def decorator(fn: PresetFn) -> PresetFn:
            _register(name, fn)
            return fn

        return decorator
