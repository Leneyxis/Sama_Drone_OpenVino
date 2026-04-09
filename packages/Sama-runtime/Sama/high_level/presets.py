"""Built-in Sama pipeline presets.

All presets are registered into the global
:data:`~Sama.high_level.drone._PRESET_REGISTRY` when this module is
imported.  The :class:`~Sama.high_level.drone.Drone` class imports this
module lazily so builders only pay the import cost if they use presets.

Adding a custom preset
----------------------
Use the :meth:`~Sama.high_level.drone.Drone.register_preset` decorator::

    from Sama.high_level.drone import Drone

    @Drone.register_preset("my-pipeline")
    def my_pipeline(cfg):
        return [CameraNode(cfg.camera_source), MyNode()], []

Available built-ins
-------------------
- ``detect-people``    — person-detection → FilterNode (class=person)
- ``detect-vehicles``  — vehicle-detection → FilterNode (class=vehicle)
- ``detect-faces``     — face-detection → FilterNode (class=face)
- ``track-people``     — detect-people + TrackerNode
- ``inspect-anomaly``  — person-detection + DepthNode + FilterNode
"""

from __future__ import annotations

from typing import Any

from Sama_models.schemas import ResourceBudget

from Sama.high_level.config import PipelineConfig
from Sama.high_level.drone import _register
from Sama.middleware.throttle import ThrottleMiddleware
from Sama.nodes.camera import CameraNode
from Sama.nodes.filter import FilterNode
from Sama.nodes.infer import OVInferNode
from Sama.nodes.tracker import TrackerNode
from Sama.omz.resolver import OMZResolver
from Sama.postprocessors.omz_person_det import OMZPersonDetPostprocessor


def _budget(cfg: PipelineConfig) -> ResourceBudget:
    return ResourceBudget(
        max_memory_mb=cfg.max_memory_mb,
        max_gflops=cfg.max_gflops if cfg.max_gflops is not None else 10.0,
        max_cpu_percent=cfg.max_cpu_percent,
    )


def _base_middleware(cfg: PipelineConfig) -> list[Any]:
    return [
        OMZResolver(),
        ThrottleMiddleware(cpu_high=cfg.max_cpu_percent),
    ]


# ---------------------------------------------------------------------------
# detect-people
# ---------------------------------------------------------------------------


def _detect_people(cfg: PipelineConfig) -> tuple[list[Any], list[Any]]:
    cam = CameraNode(cfg.camera_source, target_fps=cfg.camera_fps)

    model = cfg.extra.get("model")
    infer = OVInferNode(
        task=model if model and not model.endswith(".xml") else "person-detection",
        model=model if model and model.endswith(".xml") else None,
        device=cfg.device,
        precision=cfg.precision,
        postprocessor=OMZPersonDetPostprocessor(),
        budget=_budget(cfg),
    )

    filt = FilterNode(class_names=["person"], min_confidence=cfg.confidence)

    nodes: list[Any] = [cam, infer, filt]
    middleware = _base_middleware(cfg)

    cam.attach_pipeline(None)  # will be attached by Pipeline
    return nodes, middleware


_register("detect-people", _detect_people)


# ---------------------------------------------------------------------------
# detect-vehicles
# ---------------------------------------------------------------------------


def _detect_vehicles(cfg: PipelineConfig) -> tuple[list[Any], list[Any]]:
    from Sama.postprocessors.omz_person_det import OMZPersonDetPostprocessor as _PP  # noqa: PLC0415

    cam = CameraNode(cfg.camera_source, target_fps=cfg.camera_fps)
    infer = OVInferNode(
        task=cfg.extra.get("model", "vehicle-detection"),
        device=cfg.device,
        precision=cfg.precision,
        postprocessor=_PP(),
        budget=_budget(cfg),
    )
    filt = FilterNode(min_confidence=cfg.confidence)
    return [cam, infer, filt], _base_middleware(cfg)


_register("detect-vehicles", _detect_vehicles)


# ---------------------------------------------------------------------------
# detect-faces
# ---------------------------------------------------------------------------


def _detect_faces(cfg: PipelineConfig) -> tuple[list[Any], list[Any]]:
    from Sama.postprocessors.omz_person_det import OMZPersonDetPostprocessor as _PP  # noqa: PLC0415

    cam = CameraNode(cfg.camera_source, target_fps=cfg.camera_fps)
    infer = OVInferNode(
        task=cfg.extra.get("model", "face-detection"),
        device=cfg.device,
        precision=cfg.precision,
        postprocessor=_PP(),
        budget=_budget(cfg),
    )
    filt = FilterNode(min_confidence=cfg.confidence)
    return [cam, infer, filt], _base_middleware(cfg)


_register("detect-faces", _detect_faces)


# ---------------------------------------------------------------------------
# track-people
# ---------------------------------------------------------------------------


def _track_people(cfg: PipelineConfig) -> tuple[list[Any], list[Any]]:
    nodes, middleware = _detect_people(cfg)
    nodes.append(TrackerNode())
    return nodes, middleware


_register("track-people", _track_people)


# ---------------------------------------------------------------------------
# inspect-anomaly
# ---------------------------------------------------------------------------


def _inspect_anomaly(cfg: PipelineConfig) -> tuple[list[Any], list[Any]]:
    from Sama.nodes.depth import DepthNode  # noqa: PLC0415

    cam = CameraNode(cfg.camera_source, target_fps=cfg.camera_fps)
    infer = OVInferNode(
        task="person-detection",
        device=cfg.device,
        precision=cfg.precision,
        postprocessor=OMZPersonDetPostprocessor(),
        budget=_budget(cfg),
    )
    depth = DepthNode(
        task="depth-estimation",
        device=cfg.device,
    )
    filt = FilterNode(min_confidence=cfg.confidence)
    return [cam, infer, depth, filt], _base_middleware(cfg)


_register("inspect-anomaly", _inspect_anomaly)
