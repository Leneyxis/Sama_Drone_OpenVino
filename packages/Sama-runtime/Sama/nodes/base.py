"""Abstract base class for all pipeline nodes in Sama-runtime."""

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import structlog
from Sama_models.schemas import Message

if TYPE_CHECKING:
    pass

logger = structlog.get_logger()


class BaseNode(ABC):
    """Abstract base for every pipeline node.

    A node does exactly ONE thing: transform, filter, OR side-effect.
    Never combine multiple responsibilities in a single node.

    Usage example::

        class MyNode(BaseNode):
            name = "my-node"

            async def process(self, msg: Message) -> Message | None:
                # transform or filter the message
                return msg
    """

    #: Unique name for this node — used in logs and ResourceMonitor records.
    name: str = "unnamed-node"

    async def setup(self) -> None:
        """Called once before the pipeline starts processing frames.

        Override to initialise resources (open files, compile models, etc.).

        Usage example::

            async def setup(self) -> None:
                self._model = await load_model(self.model_path)
        """

    @abstractmethod
    async def process(self, msg: Message) -> Message | None:
        """Process one message and return a (possibly modified) Message.

        Return ``None`` to drop the message — downstream nodes will not see it.

        Usage example::

            async def process(self, msg: Message) -> Message | None:
                msg.meta["processed"] = True
                return msg
        """

    async def teardown(self) -> None:
        """Called once when the pipeline stops.

        Override to release resources (close files, free GPU memory, etc.).

        Usage example::

            async def teardown(self) -> None:
                self._capture.release()
        """

    def on_error(self, exc: Exception, msg: Message) -> None:
        """Called when ``process()`` raises an unhandled exception.

        The default implementation logs the error and lets the pipeline
        continue with the next message (error isolation).

        Usage example::

            def on_error(self, exc: Exception, msg: Message) -> None:
                self._error_count += 1
                super().on_error(exc, msg)
        """
        logger.error(
            "node_error",
            node_name=self.name,
            drone_id=getattr(msg, "drone_id", "unknown"),
            pipeline_id=getattr(msg, "pipeline_id", "unknown"),
            seq=getattr(msg, "seq", -1),
            exc_info=exc,
        )
