"""Branch node — fan-out a message to N parallel downstream paths.

Usage example::

    branch = Branch(paths=[
        [FilterNode(classes=["person"]), MQTTNode(topic="people")],
        [FilterNode(classes=["vehicle"]), MQTTNode(topic="vehicles")],
    ])
"""

from __future__ import annotations

import asyncio
import copy

from Sama_models.schemas import Message

from Sama.nodes.base import BaseNode


class Branch(BaseNode):
    """Fan-out node that sends a copy of each message to N downstream paths.

    Each path is a list of nodes executed sequentially. All paths run
    concurrently via ``asyncio.gather``.

    Usage example::

        branch = Branch(paths=[
            [NodeA(), NodeB()],
            [NodeC()],
        ])
    """

    name: str = "branch"

    def __init__(self, paths: list[list[BaseNode]]) -> None:
        self.paths = paths

    async def setup(self) -> None:
        """Set up all downstream nodes in every path.

        Usage example::

            await branch.setup()
        """
        for path in self.paths:
            for node in path:
                await node.setup()

    async def process(self, msg: Message) -> Message | None:
        """Fan-out *msg* to all paths concurrently; return the original message.

        Usage example::

            result = await branch.process(msg)
        """
        async def _run_path(path: list[BaseNode], m: Message) -> None:
            current: Message | None = m
            for node in path:
                if current is None:
                    break
                current = await node.process(current)

        copies = [copy.deepcopy(msg) for _ in self.paths]
        await asyncio.gather(
            *(_run_path(path, c) for path, c in zip(self.paths, copies, strict=False))
        )
        return msg

    async def teardown(self) -> None:
        """Tear down all downstream nodes.

        Usage example::

            await branch.teardown()
        """
        for path in self.paths:
            for node in path:
                await node.teardown()
