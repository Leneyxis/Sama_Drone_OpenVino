"""MQTTNode — publish TelemetryFrame snapshots to an MQTT broker.

Each processed message triggers one MQTT publish with a
:class:`~Sama_models.schemas.TelemetryFrame` JSON payload.  The payload
includes the current ``ResourceSnapshot`` so the ground station can track
hardware health in real time.

Requires the optional ``paho-mqtt`` package
(``pip install Sama-runtime[mqtt]``).

Usage example::

    from Sama.nodes.mqtt import MQTTNode

    mqtt = MQTTNode(
        broker="localhost",
        topic="sama/drone-1/telemetry",
        port=1883,
    )
    pipeline = Pipeline(nodes=[cam, infer, mqtt])
    pipeline.run()
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import structlog
from Sama_models.schemas import Message, ResourceSnapshot, TelemetryFrame

from Sama.nodes.base import BaseNode

if TYPE_CHECKING:
    pass

logger = structlog.get_logger()


class MQTTNode(BaseNode):
    """Publish a :class:`~Sama_models.schemas.TelemetryFrame` per frame.

    The :class:`~Sama_models.schemas.ResourceSnapshot` is pulled from the
    pipeline's :class:`~Sama.resource.monitor.ResourceMonitor` — set
    ``resource_monitor`` after construction to wire it up automatically.

    Usage example::

        mqtt_node = MQTTNode("mqtt.example.com", "sama/telemetry")
        mqtt_node.resource_monitor = pipeline.resources
        pipeline = Pipeline(nodes=[cam, infer, mqtt_node])
    """

    name = "mqtt"

    def __init__(
        self,
        broker: str,
        topic: str,
        *,
        port: int = 1883,
        client_id: str = "",
        qos: int = 0,
        retain: bool = False,
    ) -> None:
        self._broker = broker
        self._topic = topic
        self._port = port
        self._client_id = client_id
        self._qos = qos
        self._retain = retain

        self._client: Any = None
        self._resource_monitor: Any = None

    @property
    def resource_monitor(self) -> object:
        """Optional :class:`~Sama.resource.monitor.ResourceMonitor` reference."""
        return self._resource_monitor

    @resource_monitor.setter
    def resource_monitor(self, monitor: object) -> None:
        self._resource_monitor = monitor

    async def setup(self) -> None:
        """Connect to the MQTT broker and start the background network loop."""
        try:
            import paho.mqtt.client as mqtt  # noqa: PLC0415
        except ImportError as exc:
            raise RuntimeError(
                "MQTTNode requires paho-mqtt.  "
                "Install with:  pip install Sama-runtime[mqtt]"
            ) from exc

        self._client = mqtt.Client(client_id=self._client_id)
        self._client.on_connect = self._on_connect
        self._client.on_disconnect = self._on_disconnect
        self._client.connect(self._broker, self._port, keepalive=60)
        self._client.loop_start()
        logger.info("mqtt_connected", broker=self._broker, topic=self._topic)

    async def teardown(self) -> None:
        """Stop the MQTT loop and disconnect cleanly."""
        if self._client is not None:
            self._client.loop_stop()
            self._client.disconnect()
            self._client = None

    async def process(self, msg: Message) -> Message | None:
        """Publish a TelemetryFrame for this message.

        Usage example::

            result = await mqtt_node.process(msg)
        """
        if self._client is None:
            return msg

        resource = (
            self._resource_monitor.snapshot
            if self._resource_monitor is not None
            else ResourceSnapshot()
        )

        telemetry = TelemetryFrame(
            drone_id=msg.drone_id,
            pipeline_id=msg.pipeline_id,
            seq=msg.seq,
            timestamp=msg.timestamp,
            resource=resource,
            detection_count=len(msg.detections),
            track_count=len(msg.tracks),
        )

        payload = telemetry.model_dump_json()
        self._client.publish(self._topic, payload, qos=self._qos, retain=self._retain)
        return msg

    # ------------------------------------------------------------------
    # paho callbacks
    # ------------------------------------------------------------------

    def _on_connect(
        self, client: object, userdata: object, flags: object, rc: int
    ) -> None:
        if rc == 0:
            logger.debug("mqtt_broker_connected", broker=self._broker)
        else:
            logger.warning("mqtt_connect_failed", rc=rc)

    def _on_disconnect(
        self, client: object, userdata: object, rc: int
    ) -> None:
        logger.debug("mqtt_disconnected", rc=rc)
