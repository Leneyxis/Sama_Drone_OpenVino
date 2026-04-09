# Sama Drone OpenVINO

Pipeline-first **OpenVINO** SDK for drone edge devices: **Sama-runtime** (edge), **Sama-core** (ground station), **Sama-models** (shared schemas). LGPL-2.1.

**Repository:** [github.com/Leneyxis/Sama_Drone_OpenVino](https://github.com/Leneyxis/Sama_Drone_OpenVino)

---

## What’s implemented

| Phase | Scope |
|--------|--------|
| **0–1** | Monorepo packages, base node/middleware/postprocessor, async `Pipeline`, `ResourceMonitor`, `Branch` |
| **2** | **Nodes:** `CameraNode`, `OVInferNode` (blob cache, thread-safe hot-swap), `FilterNode`, `DepthNode` (MiDaS), `TrackerNode` (SORT), `RecordNode`, `MQTTNode`, `MAVLinkNode`, `ModelSyncNode`; **postprocessors:** YOLOv8, OMZ person detection |
| **3** | **OMZ:** `catalogue.yml` (7 tasks / 12 candidates by GFLOPS), `models/configs/*.yml`, `OMZDownloader` (CDN → `~/.Sama/omz`, optional SHA-256), `OMZResolver` (local path → URL pair → catalogue budget → `omz_downloader` fallback), `candidate_from_urls()`; `model_url_xml` / `model_url_bin` on `OVInferNode` |
| **4** | **Middleware:** `SharedCoreMiddleware`, `ThrottleMiddleware`, `ModelSwapMiddleware` |
| **5** | **Resource monitoring:** async psutil + OpenVINO perf hints, `ResourceStats` on messages, alerts |
| **6** | **Sama-models:** Pydantic v2 — `Message`, `Detection`, `TelemetryFrame`, `ResourceStats`, `ResourceBudget`, `ModelManifest`, etc. |
| **7** | **High-level API:** `Drone.connect()`, `PipelineBuilder`, `PipelineConfig`, presets (`detect-people`, `detect-vehicles`, `detect-faces`, `track-people`, `inspect-anomaly`), `@Drone.register_preset` |
| **8** | **Sama-core:** FastAPI (health, fleet, models, telemetry), SQLAlchemy async ORM, MinIO storage, model registry, MQTT telemetry ingest |
| **9** | **CLI** (typer): `doctor`, `benchmark`, `omz`, `init`, `export`; `BenchmarkHarness` (p50/p95/p99, peak memory); `models/export/yolov8_export.py`; examples: `minimal_hello_world`, `power_line_inspection`, `vehicle_counter` |

### Tests

OMZ resolver (four strategies, URL validation, `candidate_from_urls`, catalogue), high-level API, ground station (SQLite + mocked MinIO), nodes, middleware, pipeline, resource monitor, schemas.

---

## Repo layout

```
packages/
  Sama-runtime/   # Pipeline, nodes, middleware, OMZ, CLI, high-level API
  Sama-core/      # Ground station API, registry, telemetry
  Sama-models/    # Shared Pydantic schemas
models/           # OMZ per-model configs, benchmark harness, YOLOv8 export
examples/         # Sample apps
infra/            # docker-compose, etc.
tests/
```

## Quick start

```bash
# From repo root
pip install -e packages/Sama-models -e packages/Sama-runtime

python -c "from Sama import Pipeline; from Sama_models.schemas import Message; print('Sama SDK OK')"
```

Ground station (optional):

```bash
pip install -e packages/Sama-core
```

CLI (after runtime install):

```bash
sama --help
```

---

**Author:** leneyxis
