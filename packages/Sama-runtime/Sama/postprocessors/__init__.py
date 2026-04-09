"""Sama.postprocessors — inference output decoders."""

from Sama.postprocessors.base import BasePostprocessor
from Sama.postprocessors.omz_person_det import OMZPersonDetPostprocessor
from Sama.postprocessors.yolov8 import YOLOv8Postprocessor

__all__ = [
    "BasePostprocessor",
    "OMZPersonDetPostprocessor",
    "YOLOv8Postprocessor",
]
