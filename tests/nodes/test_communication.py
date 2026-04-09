"""Tests for Phase 6 communication nodes: MAVLink, MQTT, ModelSync."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from Sama.nodes.mavlink import MAVLinkCommand, MAVLinkNode
from Sama.nodes.model_sync import ModelSyncNode
from Sama.nodes.mqtt import MQTTNode
from Sama_models.schemas import Detection, Message

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

FIXTURE_XML = Path(__file__).parent.parent / "fixtures" / "test_model.xml"


def _msg(seq: int = 0, detections: list[Detection] | None = None) -> Message:
    return Message(
        seq=seq,
        drone_id="drone-1",
        pipeline_id="pipe-1",
        detections=detections or [],
    )


def _det(cls: str = "person", conf: float = 0.9) -> Detection:
    return Detection(
        bbox=(10.0, 20.0, 100.0, 200.0),
        confidence=conf,
        class_name=cls,
        class_id=0,
    )


# ---------------------------------------------------------------------------
# MAVLinkCommand enum
# ---------------------------------------------------------------------------


def test_mavlink_command_members() -> None:
    expected = {"HOVER", "AVOID_LEFT", "AVOID_RIGHT", "RTL", "CONTINUE"}
    assert {c.name for c in MAVLinkCommand} == expected


# ---------------------------------------------------------------------------
# MAVLinkNode
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mavlink_setup_raises_without_pymavlink() -> None:
    """setup() should raise RuntimeError when pymavlink is not installed."""
    node = MAVLinkNode("udp:127.0.0.1:14550", action_fn=lambda d: None)
    with patch.dict("sys.modules", {"pymavlink": None, "pymavlink.mavutil": None}), pytest.raises(
        (RuntimeError, TypeError)
    ):
        await node.setup()


@pytest.mark.asyncio
async def test_mavlink_calls_action_fn() -> None:
    """process() must invoke action_fn with the message's detections."""
    called_with: list[list[Detection]] = []

    def my_action(dets: list[Detection]) -> MAVLinkCommand | None:
        called_with.append(dets)
        return MAVLinkCommand.HOVER

    node = MAVLinkNode("udp:127.0.0.1:14550", action_fn=my_action)
    node._mav = MagicMock()  # bypass setup

    dets = [_det()]
    msg = _msg(detections=dets)
    result = await node.process(msg)

    assert result is not None
    assert len(called_with) == 1
    assert called_with[0] == dets


@pytest.mark.asyncio
async def test_mavlink_sends_hover_command() -> None:
    """When action_fn returns HOVER, the MAVLink command_long should be sent."""
    mock_mav = MagicMock()

    node = MAVLinkNode("udp:127.0.0.1:14550", action_fn=lambda d: MAVLinkCommand.HOVER)
    node._mav = mock_mav

    msg = _msg(detections=[_det()])
    await node.process(msg)

    mock_mav.mav.command_long_send.assert_called_once()


@pytest.mark.asyncio
async def test_mavlink_no_command_when_action_returns_none() -> None:
    """When action_fn returns None, no MAVLink message should be sent."""
    mock_mav = MagicMock()

    node = MAVLinkNode("udp:127.0.0.1:14550", action_fn=lambda d: None)
    node._mav = mock_mav

    await node.process(_msg())

    mock_mav.mav.command_long_send.assert_not_called()
    mock_mav.mav.set_position_target_local_ned_send.assert_not_called()


@pytest.mark.asyncio
async def test_mavlink_sends_rtl_command() -> None:
    mock_mav = MagicMock()
    node = MAVLinkNode("", action_fn=lambda d: MAVLinkCommand.RTL)
    node._mav = mock_mav
    await node.process(_msg(detections=[_det()]))
    mock_mav.mav.command_long_send.assert_called_once()
    # First positional arg (after target/component) should be MAV_CMD_NAV_RTL = 20
    call_args = mock_mav.mav.command_long_send.call_args[0]
    assert call_args[2] == 20


@pytest.mark.asyncio
async def test_mavlink_sends_avoid_left_command() -> None:
    mock_mav = MagicMock()
    node = MAVLinkNode("", action_fn=lambda d: MAVLinkCommand.AVOID_LEFT)
    node._mav = mock_mav
    await node.process(_msg(detections=[_det()]))
    mock_mav.mav.set_position_target_local_ned_send.assert_called_once()


@pytest.mark.asyncio
async def test_mavlink_battery_callback_called() -> None:
    """Battery percentage extracted from SYS_STATUS should invoke callback."""
    battery_updates: list[float] = []
    node = MAVLinkNode("", action_fn=lambda d: None)
    node.set_battery_callback(battery_updates.append)

    mock_status = MagicMock()
    mock_status.battery_remaining = 75

    mock_mav = MagicMock()
    mock_mav.recv_match.return_value = mock_status
    node._mav = mock_mav

    await node.process(_msg())

    assert battery_updates == [75.0]


@pytest.mark.asyncio
async def test_mavlink_teardown_closes_connection() -> None:
    mock_mav = MagicMock()
    node = MAVLinkNode("", action_fn=lambda d: None)
    node._mav = mock_mav
    await node.teardown()
    mock_mav.close.assert_called_once()
    assert node._mav is None


# ---------------------------------------------------------------------------
# MQTTNode
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mqtt_setup_raises_without_paho() -> None:
    """setup() should raise RuntimeError when paho-mqtt is not installed."""
    node = MQTTNode("localhost", "test/topic")
    paho_mods = {"paho": None, "paho.mqtt": None, "paho.mqtt.client": None}
    with patch.dict("sys.modules", paho_mods), pytest.raises((RuntimeError, TypeError)):
        await node.setup()


@pytest.mark.asyncio
async def test_mqtt_publishes_telemetry() -> None:
    """process() should call client.publish with a JSON TelemetryFrame."""
    mock_client = MagicMock()

    node = MQTTNode("localhost", "sama/telemetry", qos=1)
    node._client = mock_client

    msg = _msg(seq=5, detections=[_det()])
    msg.timestamp = 1700000000.0
    result = await node.process(msg)

    assert result is not None
    mock_client.publish.assert_called_once()
    call = mock_client.publish.call_args
    topic = call[0][0]
    payload = call[0][1]
    qos = call[1]["qos"]

    assert topic == "sama/telemetry"
    assert qos == 1
    data = json.loads(payload)
    assert data["drone_id"] == "drone-1"
    assert data["seq"] == 5
    assert data["detection_count"] == 1


@pytest.mark.asyncio
async def test_mqtt_includes_resource_snapshot() -> None:
    """TelemetryFrame payload should include the resource snapshot when monitor set."""
    from Sama.resource.monitor import ResourceMonitor

    mock_client = MagicMock()
    node = MQTTNode("localhost", "sama/tel")
    node._client = mock_client

    monitor = ResourceMonitor()
    monitor.record("test", latency_ms=10.0, mem_delta=0.0, cpu_delta=0.0)
    node.resource_monitor = monitor

    await node.process(_msg())

    payload = json.loads(mock_client.publish.call_args[0][1])
    assert "resource" in payload
    assert "node_latency_ms" in payload["resource"]


@pytest.mark.asyncio
async def test_mqtt_no_client_passes_through() -> None:
    """process() with no client should pass msg through without error."""
    node = MQTTNode("localhost", "topic")
    assert node._client is None
    result = await node.process(_msg())
    assert result is not None


@pytest.mark.asyncio
async def test_mqtt_teardown_disconnects() -> None:
    mock_client = MagicMock()
    node = MQTTNode("localhost", "t")
    node._client = mock_client
    await node.teardown()
    mock_client.loop_stop.assert_called_once()
    mock_client.disconnect.assert_called_once()
    assert node._client is None


# ---------------------------------------------------------------------------
# ModelSyncNode
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_model_sync_passes_through() -> None:
    """process() should always return msg unchanged."""
    mock_infer = MagicMock()
    node = ModelSyncNode("http://example.com/manifest", mock_infer, poll_interval=9999)
    await node.setup()

    result = await node.process(_msg(seq=42))
    await node.teardown()

    assert result is not None
    assert result.seq == 42


@pytest.mark.asyncio
async def test_model_sync_triggers_reload_on_new_version(tmp_path: Path) -> None:
    """When manifest returns a new version, infer_node.reload should be called."""
    pytest.importorskip("openvino")
    from Sama.nodes.infer import OVInferNode
    from Sama.postprocessors.omz_person_det import OMZPersonDetPostprocessor

    xml_path = FIXTURE_XML

    with patch("Sama.nodes.infer._CACHE_DIR", tmp_path / "cache"):
        infer = OVInferNode(model=xml_path, postprocessor=OMZPersonDetPostprocessor())
        await infer.setup()

    manifest = {
        "version": "v2",
        "model_url": xml_path.as_uri(),
        "bin_url": xml_path.with_suffix(".bin").as_uri(),
    }

    reload_calls: list[object] = []

    def fake_reload(path: object) -> None:
        reload_calls.append(path)

    infer.reload = fake_reload  # type: ignore[method-assign]

    node = ModelSyncNode(
        "http://example.com/manifest",
        infer,
        poll_interval=9999,
        cache_dir=tmp_path / "sync",
    )

    with (
        patch.object(node, "_fetch_manifest", return_value=manifest),
        patch.object(node, "_download_model", return_value=xml_path),
    ):
        await node._check_and_reload()

    assert len(reload_calls) == 1
    assert node._current_version == "v2"

    await infer.teardown()


@pytest.mark.asyncio
async def test_model_sync_skips_reload_on_same_version(tmp_path: Path) -> None:
    """No reload when the manifest version hasn't changed."""
    mock_infer = MagicMock()
    node = ModelSyncNode("http://x", mock_infer, poll_interval=9999)
    node._current_version = "v1"

    manifest = {"version": "v1", "model_url": "http://x/model.xml", "bin_url": ""}
    with patch.object(node, "_fetch_manifest", return_value=manifest):
        await node._check_and_reload()

    mock_infer.reload.assert_not_called()


@pytest.mark.asyncio
async def test_model_sync_handles_fetch_error_gracefully() -> None:
    """A network error during manifest fetch should not crash the node."""
    mock_infer = MagicMock()
    node = ModelSyncNode("http://x", mock_infer, poll_interval=9999)

    with patch.object(node, "_fetch_manifest", return_value=None):
        await node._check_and_reload()

    mock_infer.reload.assert_not_called()


@pytest.mark.asyncio
async def test_model_sync_teardown_cancels_task() -> None:
    """teardown() should cancel the polling background task."""
    mock_infer = MagicMock()
    node = ModelSyncNode("http://x", mock_infer, poll_interval=9999)
    await node.setup()

    assert node._poll_task is not None
    assert not node._poll_task.done()

    await node.teardown()

    assert node._poll_task is None


@pytest.mark.asyncio
async def test_model_sync_download_caches_files(tmp_path: Path) -> None:
    """Downloaded model files should be cached in version-specific directory."""
    mock_infer = MagicMock()
    cache = tmp_path / "sync"
    node = ModelSyncNode("http://x", mock_infer, poll_interval=9999, cache_dir=cache)

    xml_content = b"<net/>"
    bin_content = b""

    def fake_urlopen(url: str, timeout: int = 10) -> object:
        content = xml_content if url.endswith(".xml") else bin_content
        m = MagicMock()
        m.__enter__ = lambda s: s
        m.__exit__ = MagicMock(return_value=False)
        m.read = MagicMock(side_effect=[content, b""])
        return m

    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
        result = node._download_model("v3", "http://x/model.xml", "http://x/model.bin")

    assert result is not None
    assert result.exists()
    assert result.parent.name == "v3"
