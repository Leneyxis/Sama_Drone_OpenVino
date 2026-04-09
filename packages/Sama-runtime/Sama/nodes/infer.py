"""OpenVINO inference node with compilation cache and thread-safe hot-swap.

Usage example::

    from Sama.nodes.infer import OVInferNode
    from Sama.postprocessors.yolov8 import YOLOv8Postprocessor

    node = OVInferNode(
        model="path/to/best.xml",
        device="AUTO",
        precision="INT8",
        postprocessor=YOLOv8Postprocessor(conf_threshold=0.25),
    )
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import structlog
from numpy.typing import NDArray
from Sama_models.schemas import Message, ResourceBudget

from Sama.nodes.base import BaseNode

if TYPE_CHECKING:
    from Sama.postprocessors.base import BasePostprocessor

logger = structlog.get_logger()

_CACHE_DIR = Path.home() / ".Sama" / "compiled"


def _md5(path: Path) -> str:
    h = hashlib.md5(usedforsecurity=False)
    h.update(path.read_bytes())
    return h.hexdigest()


def _letterbox(
    img: NDArray[Any],
    target_h: int,
    target_w: int,
) -> tuple[NDArray[Any], float, int, int]:
    """Resize *img* to *(target_h, target_w)* with grey letterbox padding.

    Returns ``(padded_img, scale, pad_top, pad_left)``.
    """
    import cv2  # noqa: PLC0415 — optional import; opencv listed in deps

    h, w = img.shape[:2]
    scale = min(target_h / h, target_w / w)
    new_h, new_w = int(h * scale), int(w * scale)

    resized: NDArray[Any] = cv2.resize(
        img, (new_w, new_h), interpolation=cv2.INTER_LINEAR
    )

    pad_top = (target_h - new_h) // 2
    pad_left = (target_w - new_w) // 2
    pad_bottom = target_h - new_h - pad_top
    pad_right = target_w - new_w - pad_left

    padded: NDArray[Any] = cv2.copyMakeBorder(
        resized,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114),
    )
    return padded, scale, pad_top, pad_left


class OVInferNode(BaseNode):
    """Pipeline node that runs OpenVINO inference on each frame.

    Supports task-based resolution via :class:`~Sama.omz.resolver.OMZResolver`
    middleware, a compilation blob cache under ``~/.Sama/compiled/``, and
    thread-safe hot-swap via :meth:`reload`.

    Usage example::

        node = OVInferNode(
            model="path/to/model.xml",
            device="AUTO",
            precision="INT8",
            postprocessor=YOLOv8Postprocessor(conf_threshold=0.25),
        )
        pipeline = Pipeline(nodes=[source_node, node])
        pipeline.run()
    """

    name = "ov-infer"

    def __init__(
        self,
        *,
        task: str | None = None,
        model: str | Path | None = None,
        model_url_xml: str | None = None,
        model_url_bin: str | None = None,
        device: str = "AUTO",
        precision: str = "INT8",
        postprocessor: BasePostprocessor,
        budget: ResourceBudget | None = None,
    ) -> None:
        self.task = task
        self.model = Path(model) if model is not None else None
        self.model_url_xml = model_url_xml
        self.model_url_bin = model_url_bin
        self.device = device
        self.precision = precision
        self.postprocessor = postprocessor
        self.budget = budget or ResourceBudget()

        if model_url_xml and not model_url_bin:
            raise ValueError("model_url_bin is required when model_url_xml is set")
        if model_url_bin and not model_url_xml:
            raise ValueError("model_url_xml is required when model_url_bin is set")

        # OMZResolver writes this before setup() is called
        self._resolved_model_path: Path | None = None
        # SharedCoreMiddleware injects a shared ov.Core here before setup()
        self._ov_core: Any = None

        self._compiled: Any = None
        self._infer_request: Any = None
        self._input_shape: tuple[int, int, int, int] = (1, 3, 640, 640)
        self._lock = threading.Lock()
        self._executor: concurrent.futures.ThreadPoolExecutor | None = None

    # ------------------------------------------------------------------
    # lifecycle
    # ------------------------------------------------------------------

    async def setup(self) -> None:
        """Compile the model (or load from cache) and warm up with a blank frame."""
        import asyncio

        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="ov-infer"
        )
        xml_path = self._resolve_xml_path()
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(self._executor, self._compile_and_warm, xml_path)
        logger.info(
            "ov_infer_ready",
            node=self.name,
            model=str(xml_path),
            device=self.device,
            precision=self.precision,
        )

    async def teardown(self) -> None:
        """Release the compiled model and thread pool."""
        with self._lock:
            self._compiled = None
            self._infer_request = None
        if self._executor is not None:
            self._executor.shutdown(wait=False)
            self._executor = None

    # ------------------------------------------------------------------
    # main processing
    # ------------------------------------------------------------------

    async def process(self, msg: Message) -> Message | None:
        """Letterbox-preprocess *msg.frame*, run OV inference, decode detections.

        Skips inference if ``msg.frame`` is ``None``.
        """
        import asyncio

        if msg.frame is None:
            return msg

        frame: NDArray[Any] = np.asarray(msg.frame)
        orig_shape: tuple[int, int] = (int(frame.shape[0]), int(frame.shape[1]))

        if self._executor is None:
            return msg

        loop = asyncio.get_event_loop()
        detections = await loop.run_in_executor(
            self._executor, self._run_inference, frame, orig_shape
        )
        msg.detections = detections
        return msg

    # ------------------------------------------------------------------
    # hot-swap
    # ------------------------------------------------------------------

    def reload(self, new_model_path: str | Path) -> None:
        """Non-blocking hot-swap of the compiled model.

        Compilation runs in the background thread pool. Inference continues
        with the old model until the swap completes atomically.

        Usage example::

            node.reload("path/to/lighter_model.xml")
        """
        new_path = Path(new_model_path)
        if self._executor is None:
            logger.warning("ov_reload_before_setup", node=self.name)
            return

        def _do_swap() -> None:
            try:
                compiled, request, shape = self._do_compile(new_path)
                with self._lock:
                    self._compiled = compiled
                    self._infer_request = request
                    self._input_shape = shape
                logger.info("ov_reload_complete", node=self.name, model=str(new_path))
            except Exception as exc:
                logger.error("ov_reload_failed", node=self.name, exc_info=exc)

        self._executor.submit(_do_swap)

    # ------------------------------------------------------------------
    # private helpers
    # ------------------------------------------------------------------

    def _resolve_xml_path(self) -> Path:
        if self._resolved_model_path is not None:
            return self._resolved_model_path
        if self.model is not None:
            return self.model
        raise ValueError(
            f"OVInferNode '{self.name}': no model path. "
            "Pass model= or attach OMZResolver middleware with task= set."
        )

    def _cache_path(self, xml_path: Path) -> Path:
        key = f"{_md5(xml_path)}_{self.device}_{self.precision}"
        return _CACHE_DIR / f"{key}.blob"

    def _get_core(self) -> Any:
        """Return the shared Core (if injected) or create a new one."""
        import openvino as ov  # noqa: PLC0415

        return self._ov_core if self._ov_core is not None else ov.Core()

    def _do_compile(
        self, xml_path: Path
    ) -> tuple[Any, Any, tuple[int, int, int, int]]:
        """Compile model and return *(compiled, infer_request, input_shape)*.

        Reads from blob cache when available; writes cache on first compile.
        """

        _CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache_path = self._cache_path(xml_path)
        core = self._get_core()

        config: dict[str, str] = {}

        if cache_path.exists():
            logger.debug("ov_cache_hit", cache=str(cache_path))
            with open(cache_path, "rb") as fh:
                compiled = core.import_model(fh, self.device, config)
        else:
            model = core.read_model(str(xml_path))
            compiled = core.compile_model(model, self.device, config)
            try:
                blob: bytes = bytes(compiled.export_model())
                cache_path.write_bytes(blob)
                logger.debug("ov_cache_written", cache=str(cache_path))
            except Exception as exc:
                logger.debug("ov_cache_export_unsupported", reason=str(exc))

        infer_request = compiled.create_infer_request()

        # Determine input shape from compiled model
        try:
            inp = compiled.input(0)
            shape_obj = inp.shape
            dims = [int(shape_obj[i]) for i in range(len(shape_obj))]
            # Pad to 4 dims: N, C, H, W
            while len(dims) < 4:
                dims.append(1)
            input_shape = (dims[0], dims[1], dims[2], dims[3])
        except Exception:
            input_shape = (1, 3, 640, 640)

        return compiled, infer_request, input_shape

    def _compile_and_warm(self, xml_path: Path) -> None:
        """Compile and run one blank warmup inference (blocking, runs in thread)."""
        compiled, request, shape = self._do_compile(xml_path)
        with self._lock:
            self._compiled = compiled
            self._infer_request = request
            self._input_shape = shape

        # Warmup pass with blank frame to JIT-compile shaders etc.
        _, _, h, w = shape
        blank = np.zeros((1, 3, h, w), dtype=np.float32)
        try:
            request.infer({0: blank})
        except Exception as exc:
            logger.debug("ov_warmup_failed", exc_info=exc)

    def _run_inference(
        self, frame: NDArray[Any], orig_shape: tuple[int, int]
    ) -> list[Any]:
        """Preprocess, infer (sync in thread), decode. Returns list[Detection]."""
        with self._lock:
            request = self._infer_request
            shape = self._input_shape
            compiled = self._compiled

        if request is None or compiled is None:
            return []

        _, _, target_h, target_w = shape
        padded, _scale, _pad_top, _pad_left = _letterbox(frame, target_h, target_w)

        # BGR → RGB, HWC → NCHW float32 [0, 1]
        rgb = padded[:, :, ::-1].astype(np.float32) / 255.0
        blob = rgb.transpose(2, 0, 1)[np.newaxis, ...]  # (1, C, H, W)

        try:
            outputs = request.infer({0: blob})
        except Exception as exc:
            logger.error("ov_infer_error", node=self.name, exc_info=exc)
            return []

        raw_output: dict[str, np.ndarray[Any, Any]] = {}
        for i, out in enumerate(compiled.outputs):
            try:
                key = out.any_name
            except Exception:
                key = str(i)
            raw_output[key] = outputs[out]

        try:
            return self.postprocessor.decode(raw_output, orig_shape)
        except Exception as exc:
            logger.error("postprocessor_error", node=self.name, exc_info=exc)
            return []
