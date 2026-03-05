# Drone OpenVINO (Sama SDK)

Pipeline-first OpenVINO inference SDK for drone edge devices. Monorepo with **Sama-runtime** (edge), **Sama-core** (ground station), and **Sama-models** (shared schemas).

---

## Progress

### Done

- **Phase 0 — Foundations**
  - Three packages: `Sama-runtime`, `Sama-core`, `Sama-models` with `pyproject.toml`
  - Pydantic schemas in Sama-models: `Message`, `Detection`, `Track`, `ResourceSnapshot`, etc.
  - Base interfaces: `BaseNode`, `BaseMiddleware`, `BasePostprocessor`
  - CI (`.github/workflows`), infra (docker-compose), `.gitignore`, root tooling (ruff, mypy, pytest)

- **Phase 1 — Pipeline + ResourceMonitor**
  - `Pipeline` with async scheduler, `run()` / `run_async()`, instrumentation in `_run_node()`
  - `ResourceMonitor`: `record()`, `read_memory()`, `read_cpu()`, `snapshot`, thermal coroutine, `subscribe()` / `history()`
  - `Branch` node for fan-out
  - Tests: pipeline, resource, nodes, models

### Next (planned)

- **Phase 2** — OVInferNode, blob compilation cache, YOLOv8/OMZ postprocessors  
- **Phase 3** — OMZ catalogue, downloader, resolver middleware  
- **Phase 4** — ThrottleMiddleware, ModelSwapMiddleware, SharedCoreMiddleware  
- **Phase 5** — CameraNode, TrackerNode, FilterNode, DepthNode, RecordNode  
- **Phase 6** — MAVLinkNode, MQTTNode, ModelSyncNode  
- **Phase 7** — High-level `Drone` API, presets, `PipelineBuilder`  
- **Phase 8** — Sama-core: model registry, telemetry ingest, fleet status  
- **Phase 9** — CLI (`Sama init`, `benchmark`, `omz`, `doctor`), examples  

See **System Vision & Architecture.md** for full phase breakdown and invariants.

---

## Repo layout

```
packages/
  Sama-runtime/   # Edge: Pipeline, nodes, middleware, resource, OMZ
  Sama-core/      # Ground station: API, model registry, telemetry
  Sama-models/    # Shared Pydantic schemas only
infra/            # docker-compose, etc.
tests/
```

## Quick start

```bash
# From repo root
pip install -e packages/Sama-models -e packages/Sama-runtime

python -c "
from Sama.pipeline import Pipeline
from Sama_models.schemas import Message
print('Sama SDK OK')
"
```

---

**Author:** leneyxis
