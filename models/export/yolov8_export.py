"""YOLOv8 → ONNX → OpenVINO IR export script.

This is a *reference* script only.  Run it once to produce the IR files that
OVInferNode loads.  Requires:  ``ultralytics``, ``openvino``

Usage::

    python models/export/yolov8_export.py --model yolov8n.pt --output models/ir/yolov8n
    python models/export/yolov8_export.py --model yolov8s.pt --imgsz 640 --int8

The generated IR lives at ``<output>.xml`` + ``<output>.bin``.  Use the XML
path as the ``model=`` argument to OVInferNode.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export YOLOv8 to OpenVINO IR.")
    p.add_argument("--model", required=True, help="Path to YOLOv8 .pt checkpoint.")
    p.add_argument(
        "--output",
        default=None,
        help="Output directory/stem (default: alongside .pt file).",
    )
    p.add_argument("--imgsz", type=int, default=640, help="Square inference size.")
    p.add_argument(
        "--int8",
        action="store_true",
        help="Enable INT8 post-training quantisation (requires calibration data).",
    )
    p.add_argument(
        "--half",
        action="store_true",
        help="Export as FP16 instead of FP32.",
    )
    p.add_argument(
        "--device",
        default="cpu",
        help="Device for calibration inference (cpu / 0 for GPU).",
    )
    return p.parse_args()


def export(args: argparse.Namespace) -> Path:
    try:
        from ultralytics import YOLO  # noqa: PLC0415
    except ImportError:
        print(
            "ultralytics is required for export.  Install with:\n"
            "  pip install ultralytics",
            file=sys.stderr,
        )
        sys.exit(1)

    model = YOLO(args.model)
    output_dir = Path(args.output) if args.output else Path(args.model).parent
    output_dir.mkdir(parents=True, exist_ok=True)

    # ultralytics exports IR under <output_dir>/<name>_openvino_model/
    export_kwargs: dict[str, object] = {
        "format": "openvino",
        "imgsz": args.imgsz,
        "half": args.half,
        "int8": args.int8,
        "device": args.device,
    }

    result = model.export(**export_kwargs)  # type: ignore[arg-type]
    ir_dir = Path(str(result))
    xml_files = list(ir_dir.glob("*.xml"))
    if not xml_files:
        print(f"Export completed but no .xml found in {ir_dir}", file=sys.stderr)
        sys.exit(1)

    xml_path = xml_files[0]
    print(f"Export successful: {xml_path}")
    print(f"Use with OVInferNode(model='{xml_path}')")
    return xml_path


def main() -> None:
    args = parse_args()
    export(args)


if __name__ == "__main__":
    main()
