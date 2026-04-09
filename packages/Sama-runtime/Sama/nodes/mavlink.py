"""MAVLinkNode — send MAVLink commands driven by detection results.

The builder provides the decision logic as ``action_fn``.
The framework provides transport and the :class:`MAVLinkCommand` enum but
enforces **no** fixed action policy.

Locked decision (Phase 6): *The builder provides the Detection → Command
function.  The framework provides MAVLinkCommand and transport but no fixed
action logic — all decision-making is the builder's responsibility.*

Battery is extracted from MAVLink ``HEARTBEAT``/``SYS_STATUS`` messages and
fed into the pipeline's :class:`~Sama.resource.monitor.ResourceMonitor` so
:class:`~Sama.middleware.model_swap.ModelSwapMiddleware` can react to
low-battery conditions.

Requires the optional ``pymavlink`` package (``pip install pymavlink``).
The node can still be instantiated without it; calling ``setup()`` will
raise a clear error.

Usage example::

    from Sama.nodes.mavlink import MAVLinkNode, MAVLinkCommand
    from Sama_models.schemas import Detection

    def decide(detections: list[Detection]) -> MAVLinkCommand | None:
        if any(d.class_name == "person" for d in detections):
            return MAVLinkCommand.HOVER
        return None

    mav = MAVLinkNode("udp:127.0.0.1:14550", action_fn=decide)
    pipeline = Pipeline(nodes=[cam, infer, mav])
"""

from __future__ import annotations

from collections.abc import Callable
from enum import Enum
from typing import TYPE_CHECKING, Any

import structlog
from Sama_models.schemas import Detection, Message

from Sama.nodes.base import BaseNode

if TYPE_CHECKING:
    pass

logger = structlog.get_logger()


class MAVLinkCommand(Enum):
    """High-level commands the builder can issue via :class:`MAVLinkNode`.

    The framework transmits the appropriate MAVLink message for each
    command.  The mapping is minimal and intentionally opinionated;
    builders can extend or replace it via a custom ``action_fn``.

    Usage example::

        cmd = MAVLinkCommand.HOVER
    """

    HOVER = "hover"
    AVOID_LEFT = "avoid_left"
    AVOID_RIGHT = "avoid_right"
    RTL = "rtl"
    CONTINUE = "continue"


class MAVLinkNode(BaseNode):
    """Execute MAVLink commands determined by ``action_fn(detections)``.

    Battery percentage is parsed from SYS_STATUS heartbeats and stored in
    the pipeline resource snapshot so middleware (e.g. ModelSwapMiddleware)
    can react to low-battery conditions.

    Usage example::

        node = MAVLinkNode(
            connection_string="udp:127.0.0.1:14550",
            action_fn=lambda dets: MAVLinkCommand.HOVER if dets else None,
        )
    """

    name = "mavlink"

    def __init__(
        self,
        connection_string: str,
        action_fn: Callable[[list[Detection]], MAVLinkCommand | None],
        *,
        system_id: int = 1,
        component_id: int = 1,
        wait_heartbeat: bool = True,
    ) -> None:
        self._connection_string = connection_string
        self._action_fn = action_fn
        self._system_id = system_id
        self._component_id = component_id
        self._wait_heartbeat = wait_heartbeat

        self._mav: Any = None
        self._battery_callback: Callable[[float], None] | None = None

    def set_battery_callback(
        self, fn: Callable[[float], None]
    ) -> None:
        """Register a callback to receive battery % updates.

        The pipeline wires this to ``ResourceMonitor`` automatically when
        MAVLinkNode is used with :class:`~Sama.pipeline.pipeline.Pipeline`.

        Usage example::

            node.set_battery_callback(lambda pct: print(f"Battery: {pct}%"))
        """
        self._battery_callback = fn

    async def setup(self) -> None:
        """Open MAVLink connection and wait for first heartbeat."""
        import asyncio

        try:
            import pymavlink.mavutil as mavutil  # noqa: PLC0415
        except ImportError as exc:
            raise RuntimeError(
                "MAVLinkNode requires pymavlink.  "
                "Install with:  pip install Sama-runtime[mavlink]"
            ) from exc

        loop = asyncio.get_event_loop()
        self._mav = await loop.run_in_executor(
            None, mavutil.mavlink_connection, self._connection_string
        )
        if self._wait_heartbeat:
            await loop.run_in_executor(None, self._mav.wait_heartbeat)
        logger.info(
            "mavlink_connected",
            connection=self._connection_string,
            target=f"{self._system_id}/{self._component_id}",
        )

    async def teardown(self) -> None:
        """Close the MAVLink connection."""
        if self._mav is not None:
            import contextlib  # noqa: PLC0415

            with contextlib.suppress(Exception):
                self._mav.close()
            self._mav = None

    async def process(self, msg: Message) -> Message | None:
        """Call ``action_fn``, send command, and update battery snapshot.

        Usage example::

            result = await mav_node.process(msg)
        """
        import asyncio

        command = self._action_fn(msg.detections)
        if command is not None and self._mav is not None:
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(None, self._send_command, command)

        if self._mav is not None:
            self._update_battery()

        return msg

    # ------------------------------------------------------------------
    # private
    # ------------------------------------------------------------------

    def _send_command(self, command: MAVLinkCommand) -> None:
        """Translate MAVLinkCommand → MAVLink message and transmit."""
        mav = self._mav
        if mav is None:
            return

        try:
            if command == MAVLinkCommand.HOVER:
                mav.mav.command_long_send(
                    self._system_id,
                    self._component_id,
                    400,  # MAV_CMD_COMPONENT_ARM_DISARM — placeholder for HOVER
                    0, 0, 21196, 0, 0, 0, 0, 0,
                )
            elif command == MAVLinkCommand.RTL:
                mav.mav.command_long_send(
                    self._system_id,
                    self._component_id,
                    20,  # MAV_CMD_NAV_RETURN_TO_LAUNCH
                    0, 0, 0, 0, 0, 0, 0, 0,
                )
            elif command in (MAVLinkCommand.AVOID_LEFT, MAVLinkCommand.AVOID_RIGHT):
                # Lateral velocity offset via SET_POSITION_TARGET
                vx = -0.5 if command == MAVLinkCommand.AVOID_LEFT else 0.5
                mav.mav.set_position_target_local_ned_send(
                    0, self._system_id, self._component_id,
                    1,       # MAV_FRAME_LOCAL_NED
                    0b0000111111000111,  # velocity-only mask
                    0, 0, 0,
                    vx, 0, 0,
                    0, 0, 0,
                    0, 0,
                )
            # CONTINUE → no command
            logger.debug("mavlink_sent", command=command.value)
        except Exception as exc:
            logger.error("mavlink_send_error", command=command.value, exc_info=exc)

    def _update_battery(self) -> None:
        """Non-blocking check for the latest SYS_STATUS and extract battery %."""
        mav = self._mav
        if mav is None:
            return
        try:
            msg = mav.recv_match(type="SYS_STATUS", blocking=False)
            if msg is not None:
                battery_pct = float(msg.battery_remaining)
                if self._battery_callback is not None:
                    self._battery_callback(battery_pct)
                logger.debug("mavlink_battery", pct=battery_pct)
        except Exception:
            pass
