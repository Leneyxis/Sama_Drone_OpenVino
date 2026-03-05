"""Tests for BaseNode interface."""

from __future__ import annotations

import pytest

from Sama_models.schemas import Message
from Sama.nodes.base import BaseNode


class PassthroughNode(BaseNode):
    """Minimal concrete node for testing."""

    name = "passthrough"

    async def process(self, msg: Message) -> Message | None:
        return msg


class DropNode(BaseNode):
    """Node that always drops messages."""

    name = "drop"

    async def process(self, msg: Message) -> Message | None:
        return None


class ErrorNode(BaseNode):
    """Node that always raises."""

    name = "error"

    async def process(self, msg: Message) -> Message | None:
        raise RuntimeError("boom")


@pytest.mark.asyncio
async def test_passthrough_returns_message() -> None:
    node = PassthroughNode()
    msg = Message(seq=0, drone_id="d", pipeline_id="p")
    result = await node.process(msg)
    assert result is not None
    assert result.seq == 0


@pytest.mark.asyncio
async def test_drop_node_returns_none() -> None:
    node = DropNode()
    msg = Message(seq=0, drone_id="d", pipeline_id="p")
    result = await node.process(msg)
    assert result is None


@pytest.mark.asyncio
async def test_on_error_does_not_raise() -> None:
    node = ErrorNode()
    msg = Message(seq=0, drone_id="d", pipeline_id="p")
    node.on_error(RuntimeError("test"), msg)


@pytest.mark.asyncio
async def test_setup_teardown_defaults() -> None:
    node = PassthroughNode()
    await node.setup()
    await node.teardown()
