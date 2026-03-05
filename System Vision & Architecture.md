# System Design

Sama is a framework for building intelligent drone applications. It handles the hard infrastructure — edge inference, resource management, telemetry, OTA model updates — so builders can focus on what makes their solution unique.

This document explains the architecture: why it's structured the way it is, what the key components do, and how they fit together.

![Sama_System_Design](Sama_System_Design.png)

---

## The Problem

Every drone AI solution needs the same 80%: get a camera frame, run a model on it, act on the result, keep the drone alive while doing it, and report back to a ground station. Today every team builds this from scratch, makes the same mistakes (inference blocking the flight controller, models eating all available memory, no way to update models in the field), and ships something brittle.

Sama owns that 80%. Builders own the 20% that differentiates them — what model, what action, what mission logic.

---

## Design Principles

**Lean by default.** A pipeline with no optional features enabled uses only what it needs. No telemetry threads, no resource polling, no network calls unless explicitly opted into.

**Instrumentation, not polling.** The framework observes what's already happening rather than running a separate process to ask. Resource metrics are collected at natural inference boundaries, not on a timer.

**Open Model Zoo first.** Intel's Open Model Zoo ships ~200 pre-trained, already-optimized OpenVINO IR models. Builders should not need to train anything to get started. Sama resolves the best pre-trained model for a declared task automatically.

**Edge operates standalone.** A drone running Sama-runtime has no dependency on a ground station. The pipeline runs, inference runs, and MAVLink commands fire regardless of whether the core server is reachable.

**Two audiences, one runtime.** An app developer and a robotics engineer should both be able to use this framework productively — at different levels of abstraction — without hitting a ceiling or wading through complexity they don't need.

---

## Two-Layer API

The same runtime serves both audiences. The layer a builder chooses determines how much control they have, not which system they're running on.

### High-Level API — for app developers

```python
from sama import Drone

drone = Drone.connect('udp:127.0.0.1:14550')
drone.pipeline('detect-people')
    .max_memory_mb(512)
    .on_detection(my_callback)
    .run()
```

No pipeline knowledge required. No OpenVINO configuration. The framework picks the best pre-trained model for the task, respects the declared resource budget, and handles everything else.

### Pipeline API — for robotics engineers

```python
from sama.pipeline import Pipeline
from sama.nodes import CameraNode, OVInferNode, TrackerNode, MAVLinkNode
from sama.middleware import OMZResolver, ThrottleMiddleware

pipeline = Pipeline(
    nodes=[
        CameraNode(source=0, fps=30),
        OVInferNode(task='person-detection'),
        TrackerNode(algorithm='bytetrack'),
        MAVLinkNode(connection='udp:14550', action_fn=my_avoidance_logic),
    ],
    middleware=[OMZResolver(precision='INT8'), ThrottleMiddleware(max_cpu=60)]
)
await pipeline.run_async()
```

Direct node composition, explicit middleware, full control over every stage. The high-level API is a thin veneer over this — it constructs an equivalent pipeline internally.

---

## Package Structure

Sama is split into three packages with strict dependency rules. This matters because a drone edge board should not need to install a web server, and a ground station should not need OpenVINO.

```
sama-runtime    — runs on the drone (edge)
sama-core       — runs on the ground station
sama-models     — shared Pydantic schemas, imported by both
```

**`sama-runtime` may not import `sama-core`. `sama-core` may not import `sama-runtime`.** They communicate only through MQTT and HTTP. `sama-models` contains only schemas — zero logic, zero imports beyond pydantic and numpy.

A builder deploying to a 2GB edge board runs `pip install sama-runtime` and gets OpenVINO, MAVLink, and the pipeline engine — nothing else. A ground station operator runs `pip install sama-core` and gets FastAPI, PostgreSQL, and the model registry — nothing else.

---

## Core Components

### Pipeline

The pipeline is a directed graph of nodes. Data flows as `Message` objects — typed dataclasses that carry the camera frame, detections, tracks, depth map, and provenance metadata. Each node receives a message, enriches or filters it, and passes it downstream.

```
CameraNode → OVInferNode → TrackerNode → FilterNode → MAVLinkNode
                                                    ↘ MQTTNode
```

The runtime handles scheduling, backpressure, and error isolation between nodes. A crash in one node does not bring down the pipeline — the framework calls the node's error hook and continues.

Branching is supported natively. A `Branch` node fans one message out to multiple downstream paths simultaneously, enabling parallel processing (e.g. sending detections to both a tracker and a telemetry publisher).

### Message

The universal data type flowing through every pipeline. All nodes speak the same language:

| Field | Type | Set By |
|-------|------|--------|
| `frame` | `np.ndarray` (H,W,C) BGR | CameraNode |
| `timestamp` | `float` | CameraNode |
| `drone_id` | `str` | CameraNode |
| `detections` | `list[Detection]` | OVInferNode |
| `tracks` | `list[Track]` | TrackerNode |
| `depth_map` | `np.ndarray \| None` | DepthNode |
| `metadata` | `dict` | Any node |

All frame data is `numpy` arrays — never PIL, never torch tensors. This is the only image type that works unmodified with OpenVINO, PyTorch, and standard CV libraries.

### OVInferNode

The inference engine at the center of the framework. Wraps Intel OpenVINO Runtime and handles everything a builder shouldn't have to think about:

- **Device targeting** — uses `AUTO` by default, which dispatches to the best available hardware (CPU, iGPU, NPU, or Intel Neural Compute Stick 2) without code changes
- **Compilation caching** — first-time model compilation for a new device can take 10–30 seconds; the compiled blob is cached to disk so subsequent starts are instant
- **Warm-up** — infers one blank frame during setup to eliminate the first-frame latency spike
- **Hot-swap** — models can be swapped at runtime without stopping the pipeline, enabling OTA updates in the field
- **INT8 by default** — approximately 2–4× throughput improvement over FP32 with under 1% accuracy drop on most detection tasks

### ResourceMonitor

Always on, always free. The monitor observes what the runtime is already doing rather than running a separate process to ask.

**How it works:** the pipeline's internal `_run_node()` method wraps every node call with lightweight instrumentation — a timestamp read, a single `/proc/self/status` read, and a single `/proc/stat` read, before and after each node. No extra wakeups, no scheduler pressure. Overhead is proportional to pipeline activity.

**The one exception** is temperature. Thermal throttling on edge boards is silent — the board downclocks itself and inference latency doubles with no obvious cause, and it can happen *between* frames. A single coroutine reads `/sys/class/thermal` every 5 seconds. This is the only background task in the entire monitor.

Metrics are exposed as a side channel — `pipeline.resources` — not as messages flowing through the pipeline. Builders subscribe to snapshots or query history. The data stream is never polluted with system metrics.

### Middleware

Optional features that subscribe to `ResourceMonitor` and act on its data. Nothing runs unless explicitly passed to the pipeline.

| Middleware | What It Does |
|------------|-------------|
| `OMZResolver` | Resolves a task name to the best Open Model Zoo model for the current device and budget. Runs at setup only — zero runtime overhead. |
| `ThrottleMiddleware` | Reduces inference fps when CPU or temperature exceeds a threshold. Uses frame-skipping, never `sleep()` — the pipeline stays responsive. |
| `ModelSwapMiddleware` | Downgrades to a lighter model when memory is low or battery is critical. Upgrades back when conditions recover. |
| `SharedCoreMiddleware` | Shares a single `ov.Core()` instance across all `OVInferNode`s in a pipeline, preventing duplicate compilation and memory usage. |

---

## Open Model Zoo Integration

Intel's Open Model Zoo provides pre-trained, pre-optimized IR models across a wide range of tasks. Sama treats these as the default model source — builders declare what they want to detect, the framework handles the rest.

The `OMZResolver` middleware maintains a catalogue mapping task names to model candidates ranked by computational cost and memory footprint. At pipeline startup it selects the best candidate that fits within the declared `ResourceBudget` and downloads it if not already cached.

| Task | Lightest Candidate | GFLOPs | Memory |
|------|--------------------|--------|--------|
| `person-detection` | person-detection-0202 | 1.8 | ~8MB |
| `vehicle-detection` | vehicle-detection-0200 | 0.8 | ~2MB |
| `face-detection` | face-detection-retail-0004 | 0.6 | ~0.6MB |
| `depth-estimation` | depth-estimation-1 | ~0.5 | ~5MB |

Builders who need custom or fine-tuned models supply their own IR path directly. The OMZ path and the custom path go through the same `OVInferNode` — no special casing.

---

## Ground Station (sama-core)

The ground station is optional infrastructure — the edge runs without it. When present it provides:

**Model Registry** — versioned storage of OpenVINO IR models backed by S3-compatible object storage. Models can be uploaded, promoted to production, and pulled by edge drones via a manifest endpoint. `ModelSyncNode` on the drone polls this manifest and calls `OVInferNode.reload()` when a new version is available, without interrupting flight.

**Telemetry** — an async MQTT subscriber that persists `TelemetryFrame` records (position, attitude, battery, detections, inference latency, resource snapshot) to PostgreSQL for mission review and fleet monitoring.

**Fleet Status** — aggregates last-seen, battery level, and temperature per `drone_id` from the telemetry stream. Queryable via REST.

```
Drone edge                          Ground station
─────────────────                   ─────────────────────────────
MQTTNode  ──── telemetry ────────▶  MQTT broker → PostgreSQL
ModelSyncNode ── manifest poll ──▶  GET /models/manifest
              ◀── IR download ────  Model Registry (MinIO)
```

---

## Resource Efficiency on the Edge

Running AI on a drone is a resource-constrained problem. The drone's CPU is shared with the flight controller, telemetry stack, and potentially video encoding. Sama is designed around this reality:

**INT8 inference by default.** Most builders should never need to change this. The accuracy tradeoff is negligible for detection tasks, and the throughput and memory gains are significant.

**Frame-skipping over sleep.** When the system is under pressure, `ThrottleMiddleware` drops frames before they enter the pipeline by checking `msg.seq` modulo. `sleep()` blocks the event loop, delays MAVLink heartbeats, and risks the flight controller losing connection. Frame-skipping is invisible to all other pipeline components.

**Model tiering.** `ModelSwapMiddleware` treats OMZ model candidates as a tiered ladder. Under normal conditions the most accurate model that fits the budget runs. Under memory or battery pressure it steps down to a lighter candidate automatically and recovers when conditions improve.

**Proportional monitoring cost.** The `ResourceMonitor` has no fixed overhead. An idle pipeline does almost no monitoring work. A busy 30fps pipeline collects metrics 30 times per second — but at that rate inference is completing fast enough that the extra `/proc` reads are negligible.

---

## Extension Points

Sama is designed to be extended without forking.

**Custom nodes** implement one method:

```python
class MyNode(BaseNode):
    async def process(self, msg: Message) -> Message | None:
        # transform, filter, or produce a side effect
        # return None to drop the message
        return msg
```

**Custom presets** register a pipeline factory under a name:

```python
@Drone.register_preset('count-vehicles')
def count_vehicles(cfg: PipelineConfig) -> Pipeline:
    return Pipeline([
        CameraNode(fps=cfg.fps),
        OVInferNode(task='vehicle-detection', budget=cfg.budget),
        CounterNode(window_seconds=10),
        MQTTNode(topic='counts/vehicles'),
    ], middleware=[OMZResolver()])
```

**Custom postprocessors** handle any model output format:

```python
class MyModelPostprocessor(BasePostprocessor):
    def decode(self, raw_output: dict[str, np.ndarray], orig_shape: tuple) -> list[Detection]:
        ...
```

---

## Key Invariants

These constraints are non-negotiable. They exist to protect the properties the framework is built on.

| Invariant | Why |
|-----------|-----|
| `sama-runtime` never imports `sama-core` | Edge must run without a ground station |
| `sama-core` never imports `sama-runtime` | Ground station doesn't run inference |
| `ResourceMonitor` never polls | Polling competes with inference — self-defeating |
| `OVInferNode` defaults to INT8 | FP32 default wastes edge resources |
| `ThrottleMiddleware` never calls `sleep()` | Sleep delays MAVLink heartbeats |
| Middleware is always opt-in | Unused features must cost zero |
| IR files are never committed to git | Always resolved from OMZ cache or model registry |