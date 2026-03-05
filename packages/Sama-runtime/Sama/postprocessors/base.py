"""Abstract base class for all output decoders (postprocessors) in Sama-runtime."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
from Sama_models.schemas import Detection


class BasePostprocessor(ABC):
    """Decodes raw OpenVINO inference output into a list of Detection objects.

    Each model architecture has a different output tensor layout.
    Provide one concrete subclass per model family.

    Usage example::

        class MyPostprocessor(BasePostprocessor):
            def decode(
                self,
                raw_output: dict[str, np.ndarray[Any, Any]],
                orig_shape: tuple[int, int],
            ) -> list[Detection]:
                # parse tensors and return Detection objects
                return []
    """

    @abstractmethod
    def decode(
        self,
        raw_output: dict[str, np.ndarray[Any, Any]],
        orig_shape: tuple[int, int],
    ) -> list[Detection]:
        """Decode raw inference outputs into Detection objects.

        Args:
            raw_output:  Mapping from output layer name to numpy array,
                         exactly as returned by OpenVINO ``InferRequest``.
            orig_shape:  ``(H, W)`` of the *original* frame before any
                         letterbox/resize preprocessing. Used to scale
                         bounding boxes back to original pixel coordinates.

        Returns:
            List of :class:`~Sama_models.schemas.Detection` objects.
            May be empty if no objects are detected.

        Usage example::

            decoded = postprocessor.decode(raw_output, orig_shape=(720, 1280))
        """
