"""Sama-runtime — Pipeline-first OpenVINO inference SDK for drone edge devices.

Usage example::

    from Sama.pipeline import Pipeline
    from Sama.nodes.base import BaseNode
    from Sama_models.schemas import Message
"""

__version__ = "0.1.0"

from Sama.pipeline.pipeline import Pipeline

__all__ = ["Pipeline"]
