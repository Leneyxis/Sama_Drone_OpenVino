"""SharedCoreMiddleware — one ``ov.Core()`` shared across all OVInferNodes.

OpenVINO ``Core`` is thread-safe; sharing it avoids the overhead of
initialising multiple plugin runtimes.  The shared Core is also stored in
``pipeline.context["ov_core"]`` so custom code can access it.

``SharedCoreMiddleware.on_pipeline_start`` runs BEFORE ``node.setup()``, so
the shared Core is injected into ``node._ov_core`` before compilation starts.

Usage example::

    from Sama.middleware.shared_core import SharedCoreMiddleware

    pipeline = Pipeline(
        nodes=[source, infer_node_1, infer_node_2],
        middleware=[SharedCoreMiddleware()],
    )
    pipeline.run()
    # Both OVInferNodes share one ov.Core instance.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import structlog

from Sama.middleware.base import BaseMiddleware

if TYPE_CHECKING:
    from Sama.pipeline.pipeline import Pipeline

logger = structlog.get_logger()


class SharedCoreMiddleware(BaseMiddleware):
    """Inject a single shared ``ov.Core`` into every OVInferNode in the pipeline.

    Usage example::

        pipeline = Pipeline(
            nodes=[source, infer1, infer2],
            middleware=[SharedCoreMiddleware()],
        )
        pipeline.run()
        # infer1._ov_core is infer2._ov_core  →  True
    """

    def __init__(self) -> None:
        self._core: Any = None

    async def on_pipeline_start(self, pipeline: Pipeline) -> None:
        """Create one ``ov.Core``, inject into all OVInferNodes, store in context.

        Usage example::

            # Called automatically before node.setup() calls.
        """
        import openvino as ov  # noqa: PLC0415

        from Sama.nodes.infer import OVInferNode  # noqa: PLC0415
        from Sama.omz.resolver import _walk_nodes  # noqa: PLC0415

        self._core = ov.Core()
        pipeline.context["ov_core"] = self._core

        injected = 0
        for node in _walk_nodes(pipeline.nodes):
            if isinstance(node, OVInferNode):
                node._ov_core = self._core
                injected += 1

        logger.info("shared_core_injected", num_nodes=injected)

    async def on_pipeline_stop(self, pipeline: Pipeline) -> None:
        """Release the shared Core reference.

        Usage example::

            # Called automatically after the pipeline stops.
        """
        self._core = None
        pipeline.context.pop("ov_core", None)
