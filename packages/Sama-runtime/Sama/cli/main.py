"""Sama CLI — pipeline-first OpenVINO inference toolkit for drones.

Commands
--------
- ``sama doctor``          Check OpenVINO, devices, MQTT, and sensors
- ``sama benchmark``       Run latency + memory benchmark on current hardware
- ``sama omz list``        List available OMZ model tasks
- ``sama omz download``    Download an OMZ model by task name
- ``sama init``            Scaffold a new Sama project directory
- ``sama export``          Export a PyTorch model to OpenVINO IR

Usage example::

    sama doctor
    sama benchmark --device CPU --frames 100
    sama omz list
    sama omz download person-detection
    sama init my-drone-app
    sama export model.pt --task person-detection
"""

from __future__ import annotations

from pathlib import Path

import typer

app = typer.Typer(
    name="sama",
    help="Sama SDK — pipeline-first OpenVINO inference for drones.",
    no_args_is_help=True,
)

omz_app = typer.Typer(help="Open Model Zoo helpers.")
app.add_typer(omz_app, name="omz")


# ---------------------------------------------------------------------------
# sama doctor
# ---------------------------------------------------------------------------


@app.command()
def doctor() -> None:
    """Check that OpenVINO, devices, MQTT, and sensors are available.

    Usage example::

        sama doctor
    """
    ok = True

    # OpenVINO
    try:
        import openvino as ov  # noqa: PLC0415

        core = ov.Core()
        devices = core.available_devices
        typer.echo(f"  [OK] OpenVINO {ov.__version__}  devices: {devices}")
    except ImportError:
        typer.echo("  [FAIL] openvino not installed — run: pip install openvino")
        ok = False

    # AUTO device
    try:
        import openvino as ov  # noqa: PLC0415

        core = ov.Core()
        if "AUTO" in core.available_devices or len(core.available_devices) > 0:
            typer.echo("  [OK] AUTO device available")
        else:
            typer.echo("  [WARN] No inference devices found")
    except Exception:
        pass

    # paho-mqtt
    import importlib.util  # noqa: PLC0415

    if importlib.util.find_spec("paho") is not None:
        typer.echo("  [OK] paho-mqtt installed")
    else:
        typer.echo("  [WARN] paho-mqtt not installed (needed for MQTTNode)")

    # pymavlink
    if importlib.util.find_spec("pymavlink") is not None:
        typer.echo("  [OK] pymavlink installed")
    else:
        typer.echo("  [WARN] pymavlink not installed (needed for MAVLinkNode)")

    # opencv
    try:
        import cv2  # noqa: PLC0415

        typer.echo(f"  [OK] opencv-python {cv2.__version__}")
    except ImportError:
        typer.echo("  [FAIL] opencv-python not installed")
        ok = False

    # thermal sensor (optional)
    try:
        import psutil  # noqa: PLC0415

        temps = psutil.sensors_temperatures()
        if temps:
            typer.echo(f"  [OK] thermal sensors: {list(temps.keys())}")
        else:
            typer.echo("  [INFO] no thermal sensors reported by psutil")
    except (AttributeError, ImportError):
        typer.echo("  [INFO] psutil.sensors_temperatures() not available on this platform")

    if ok:
        typer.echo("\nDoctor: all required checks passed.")
    else:
        typer.echo("\nDoctor: some checks failed — see above.")
        raise typer.Exit(code=1)


# ---------------------------------------------------------------------------
# sama benchmark
# ---------------------------------------------------------------------------


@app.command()
def benchmark(
    device: str = typer.Option("AUTO", help="OpenVINO device (CPU, GPU, AUTO)"),
    frames: int = typer.Option(200, help="Number of synthetic frames to process"),
    width: int = typer.Option(640, help="Synthetic frame width"),
    height: int = typer.Option(480, help="Synthetic frame height"),
) -> None:
    """Run a pipeline latency benchmark and report p50/p95/p99.

    Runs a passthrough pipeline (no inference) to measure scheduler
    overhead, then reports per-node latencies from ResourceMonitor.

    Usage example::

        sama benchmark --device CPU --frames 300
    """
    import asyncio  # noqa: PLC0415
    import time  # noqa: PLC0415

    try:
        import numpy as np  # noqa: PLC0415
    except ImportError:
        typer.echo("numpy is required for benchmark — pip install numpy")
        raise typer.Exit(1) from None

    from Sama_models.schemas import Message  # noqa: PLC0415

    from Sama.nodes.base import BaseNode  # noqa: PLC0415
    from Sama.pipeline.pipeline import Pipeline  # noqa: PLC0415

    latencies: list[float] = []

    class _BenchNode(BaseNode):
        name = "bench-sink"

        async def process(self, msg: Message) -> Message | None:
            return msg

    class _SourceNode(BaseNode):
        name = "bench-source"
        _count = 0

        def __init__(self, n: int, pipeline: Pipeline) -> None:
            self._n = n
            self._pipeline = pipeline

        async def process(self, msg: Message) -> Message | None:
            if self._count >= self._n:
                self._pipeline.stop()
                return None
            self._count += 1
            t0 = time.perf_counter()
            msg.frame = np.zeros((height, width, 3), dtype=np.uint8)
            latencies.append((time.perf_counter() - t0) * 1000)
            return msg

    async def _run() -> None:
        sink = _BenchNode()
        pipeline = Pipeline(nodes=[])
        source = _SourceNode(frames, pipeline)
        pipeline.nodes = [source, sink]
        await pipeline.run_async()

    typer.echo(f"Running benchmark: {frames} frames  {width}x{height}  device={device}")
    asyncio.run(_run())

    if latencies:
        latencies.sort()
        n = len(latencies)
        p50 = latencies[int(n * 0.50)]
        p95 = latencies[int(n * 0.95)]
        p99 = latencies[int(n * 0.99)]
        typer.echo("\nFrame preparation latency (ms):")
        typer.echo(f"  p50={p50:.3f}  p95={p95:.3f}  p99={p99:.3f}  n={n}")
    else:
        typer.echo("No frames recorded.")


# ---------------------------------------------------------------------------
# sama omz list
# ---------------------------------------------------------------------------


@omz_app.command("list")
def omz_list() -> None:
    """List all OMZ task names available in the catalogue.

    Usage example::

        sama omz list
    """
    from Sama.omz.catalogue import load_catalogue  # noqa: PLC0415

    catalogue = load_catalogue()
    typer.echo("Available OMZ tasks:")
    for task_name, entry in sorted(catalogue.items()):
        typer.echo(f"  {task_name}")
        for candidate in entry.candidates:
            typer.echo(
                f"    • {candidate.name}"
                f"  {candidate.gflops:.1f} GFLOPs"
                f"  {candidate.memory_mb:.0f} MB"
                f"  {candidate.precision}"
            )


# ---------------------------------------------------------------------------
# sama omz download
# ---------------------------------------------------------------------------


@omz_app.command("download")
def omz_download(
    task: str = typer.Argument(..., help="OMZ task name, e.g. 'person-detection'"),
    max_memory_mb: float = typer.Option(2048.0, help="Memory budget in MB"),
    max_gflops: float = typer.Option(0.0, help="GFLOPS budget (0 = unlimited)"),
) -> None:
    """Download the best OMZ model for TASK within the given budget.

    Usage example::

        sama omz download person-detection --max-memory-mb 512
    """
    from Sama_models.schemas import ResourceBudget  # noqa: PLC0415

    from Sama.omz.catalogue import load_catalogue, select_candidate  # noqa: PLC0415
    from Sama.omz.downloader import OMZDownloader  # noqa: PLC0415

    budget = ResourceBudget(
        max_memory_mb=max_memory_mb,
        max_gflops=max_gflops if max_gflops > 0 else None,
    )
    catalogue = load_catalogue()
    try:
        candidate = select_candidate(catalogue, task, budget)
    except ValueError as exc:
        typer.echo(f"Error: {exc}")
        raise typer.Exit(1) from None

    typer.echo(f"Downloading {candidate.name} ({candidate.gflops:.1f} GFLOPs)…")
    downloader = OMZDownloader()
    xml_path = downloader.download(candidate)
    typer.echo(f"Saved to: {xml_path}")


# ---------------------------------------------------------------------------
# sama init
# ---------------------------------------------------------------------------


@app.command()
def init(
    name: str = typer.Argument(..., help="Project directory name"),
) -> None:
    """Scaffold a new Sama project with a minimal main.py.

    Usage example::

        sama init my-drone-app
        cd my-drone-app
        python main.py
    """
    project = Path(name)
    if project.exists():
        typer.echo(f"Error: directory '{name}' already exists.")
        raise typer.Exit(1)

    project.mkdir(parents=True)

    main_py = project / "main.py"
    main_py.write_text(
        '"""Minimal Sama drone app — generated by `sama init`."""\n\n'
        "from Sama.high_level.drone import Drone\n\n"
        "# Replace 0 with your camera index, file path, or RTSP URL.\n"
        "drone = Drone.connect(0)\n\n"
        "(\n"
        '    drone.pipeline("detect-people")\n'
        "    .max_memory_mb(1024)\n"
        "    .confidence(0.5)\n"
        "    .on_detection(lambda dets, msg: print(f'Frame {msg.seq}: {len(dets)} persons'))\n"
        "    .run()\n"
        ")\n",
        encoding="utf-8",
    )

    requirements = project / "requirements.txt"
    requirements.write_text(
        "Sama-runtime\n"
        "openvino\n"
        "opencv-python\n",
        encoding="utf-8",
    )

    typer.echo(f"Created project '{name}'.")
    typer.echo(f"  cd {name} && pip install -r requirements.txt && python main.py")


# ---------------------------------------------------------------------------
# sama export
# ---------------------------------------------------------------------------


@app.command()
def export(
    model: str = typer.Argument(..., help="Path to PyTorch .pt model file"),
    task: str = typer.Option("detect", help="Export task hint (detect, segment, …)"),
    output_dir: str = typer.Option(".", help="Output directory for IR files"),
    half: bool = typer.Option(True, help="Export as FP16"),
) -> None:
    """Export a PyTorch/ONNX model to OpenVINO IR format.

    Requires ``ultralytics`` (for YOLOv8) or ONNX + openvino-dev.

    Usage example::

        sama export yolov8n.pt --output-dir models/ir
    """
    pt_path = Path(model)
    if not pt_path.exists():
        typer.echo(f"Error: model file '{model}' not found.")
        raise typer.Exit(1)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        from ultralytics import YOLO  # noqa: PLC0415

        typer.echo(f"Exporting {pt_path.name} via Ultralytics…")
        yolo = YOLO(str(pt_path))
        yolo.export(format="openvino", half=half)
        typer.echo(f"Export complete — IR files in {out_dir}")
    except ImportError:
        typer.echo(
            "ultralytics not installed.  "
            "Install with: pip install ultralytics\n"
            "Or convert manually with openvino-dev:\n"
            "  mo --input_model model.onnx --output_dir ir/"
        )
        raise typer.Exit(1) from None


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    app()
