"""Sama.high_level — Drone class, PipelineBuilder, and preset registry."""

# Import presets so they self-register into the global registry
import Sama.high_level.presets as _presets  # noqa: F401, E402
from Sama.high_level.builder import PipelineBuilder
from Sama.high_level.config import PipelineConfig
from Sama.high_level.drone import Drone

__all__ = [
    "Drone",
    "PipelineBuilder",
    "PipelineConfig",
]
