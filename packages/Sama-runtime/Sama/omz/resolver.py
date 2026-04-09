"""OMZResolver middleware — resolves and downloads models for OVInferNodes at startup.

Resolution order for each OVInferNode
--------------------------------------
1. ``model=`` path is set           → use it directly (local file, no download).
2. ``model_url_xml/bin=`` are set   → download from those URLs and cache.
3. ``task=`` is in the catalogue    → pick best candidate by ResourceBudget, download.
4. ``task=`` not in the catalogue   → fall back to ``omz_downloader`` from
   ``openvino-dev`` (if installed) to fetch the named model.

Usage example::

    from Sama.omz.resolver import OMZResolver
    from Sama.nodes.infer import OVInferNode
    from Sama.postprocessors.omz_person_det import OMZPersonDetPostprocessor

    # --- Catalogue task (fast path) ---
    node = OVInferNode(
        task="person-detection",
        postprocessor=OMZPersonDetPostprocessor(),
    )

    # --- Any OMZ model by name (openvino-dev fallback) ---
    node = OVInferNode(
        task="action-recognition-0001-encoder",
        postprocessor=MyPostprocessor(),
    )

    # --- Custom / private model from URL ---
    node = OVInferNode(
        model_url_xml="https://my-server/model.xml",
        model_url_bin="https://my-server/model.bin",
        postprocessor=MyPostprocessor(),
    )

    pipeline = Pipeline(nodes=[source, node], middleware=[OMZResolver()])
    pipeline.run()
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import structlog

from Sama.middleware.base import BaseMiddleware
from Sama.omz.catalogue import ModelCandidate, load_catalogue, select_candidate
from Sama.omz.downloader import OMZDownloader

if TYPE_CHECKING:
    from Sama.nodes.base import BaseNode
    from Sama.pipeline.pipeline import Pipeline

logger = structlog.get_logger()

# Cache dir used when omz_downloader writes files
_OMZ_CACHE_DIR = Path.home() / ".Sama" / "omz"


class OMZResolver(BaseMiddleware):
    """Middleware that resolves OMZ model paths for OVInferNodes before pipeline start.

    Usage example::

        resolver = OMZResolver()
        pipeline = Pipeline(nodes=[source, infer_node], middleware=[resolver])
        pipeline.run()
    """

    def __init__(self, downloader: OMZDownloader | None = None) -> None:
        self._downloader = downloader or OMZDownloader()
        self._catalogue = load_catalogue()

    async def on_pipeline_start(self, pipeline: Pipeline) -> None:
        """Resolve and download OMZ models for all OVInferNodes.

        Usage example::

            # Called automatically by Pipeline.run_async()
        """
        for node in _walk_nodes(pipeline.nodes):
            await self._resolve_node(node, pipeline)

    # ------------------------------------------------------------------
    # private helpers
    # ------------------------------------------------------------------

    async def _resolve_node(self, node: BaseNode, pipeline: Pipeline) -> None:
        """Resolve one OVInferNode — tries all resolution strategies in order."""
        from Sama.nodes.infer import OVInferNode  # noqa: PLC0415

        if not isinstance(node, OVInferNode):
            return

        import asyncio  # noqa: PLC0415

        loop = asyncio.get_event_loop()

        # ------------------------------------------------------------------
        # Strategy 1: local model= path (already set, nothing to do)
        # ------------------------------------------------------------------
        if node.model is not None:
            logger.debug("omz_local_model", node=node.name, path=str(node.model))
            node._resolved_model_path = node.model
            return

        # ------------------------------------------------------------------
        # Strategy 2: explicit URL pair — download and cache
        # ------------------------------------------------------------------
        if node.model_url_xml and node.model_url_bin:
            candidate = _candidate_from_urls(
                name=_name_from_url(node.model_url_xml),
                url_xml=node.model_url_xml,
                url_bin=node.model_url_bin,
            )
            logger.info(
                "omz_url_download",
                node=node.name,
                url=node.model_url_xml,
            )
            xml_path = await loop.run_in_executor(
                None, self._downloader.download, candidate
            )
            node._resolved_model_path = xml_path
            return

        if node.task is None:
            return  # no model, no task, no URLs — nothing to resolve

        task = node.task
        budget = node.budget or pipeline.budget

        # ------------------------------------------------------------------
        # Strategy 3: catalogue lookup
        # ------------------------------------------------------------------
        if task in self._catalogue:
            try:
                candidate = select_candidate(self._catalogue, task, budget)
            except ValueError as exc:
                raise RuntimeError(
                    f"OMZResolver: cannot resolve task '{task}': {exc}"
                ) from exc

            logger.info(
                "omz_resolved",
                task=task,
                model=candidate.name,
                gflops=candidate.gflops,
                memory_mb=candidate.memory_mb,
            )
            xml_path = await loop.run_in_executor(
                None, self._downloader.download, candidate
            )
            node._resolved_model_path = xml_path
            return

        # ------------------------------------------------------------------
        # Strategy 4: openvino-dev fallback (omz_downloader)
        # ------------------------------------------------------------------
        logger.info(
            "omz_not_in_catalogue",
            task=task,
            hint="falling back to openvino-dev omz_downloader",
        )
        xml_path = await loop.run_in_executor(
            None, _try_omz_downloader, task, _OMZ_CACHE_DIR
        )
        node._resolved_model_path = xml_path
        logger.info("omz_fallback_resolved", task=task, path=str(xml_path))


# ---------------------------------------------------------------------------
# Utility: build a synthetic ModelCandidate from raw URLs
# ---------------------------------------------------------------------------


def candidate_from_urls(
    url_xml: str,
    url_bin: str,
    *,
    name: str | None = None,
    gflops: float = 0.0,
    memory_mb: float = 0.0,
    precision: str = "FP16",
    input_shape: list[int] | None = None,
) -> ModelCandidate:
    """Build a :class:`~Sama.omz.catalogue.ModelCandidate` from raw URLs.

    Useful when you want to download a model that is not in the Sama catalogue
    but whose CDN URLs you know.

    Usage example::

        from Sama.omz.resolver import candidate_from_urls
        from Sama.omz.downloader import OMZDownloader

        c = candidate_from_urls(
            url_xml="https://my-server/model.xml",
            url_bin="https://my-server/model.bin",
            name="my-custom-model",
        )
        xml_path = OMZDownloader().download(c)
    """
    return _candidate_from_urls(
        name=name or _name_from_url(url_xml),
        url_xml=url_xml,
        url_bin=url_bin,
        gflops=gflops,
        memory_mb=memory_mb,
        precision=precision,
        input_shape=input_shape or [1, 3, 256, 256],
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _candidate_from_urls(
    name: str,
    url_xml: str,
    url_bin: str,
    *,
    gflops: float = 0.0,
    memory_mb: float = 0.0,
    precision: str = "FP16",
    input_shape: list[int] | None = None,
) -> ModelCandidate:
    return ModelCandidate(
        name=name,
        gflops=gflops,
        memory_mb=memory_mb,
        precision=precision,
        input_shape=input_shape or [1, 3, 256, 256],
        url_xml=url_xml,
        url_bin=url_bin,
        sha256_xml="",
        sha256_bin="",
        config=name,
    )


def _name_from_url(url: str) -> str:
    """Derive a cache-friendly model name from a URL stem."""
    stem = Path(url).stem  # e.g. "person-detection-0202" from "...0202.xml"
    return stem


def _try_omz_downloader(model_name: str, output_dir: Path) -> Path:
    """Download *model_name* via Intel's ``omz_downloader`` (openvino-dev).

    Searches for the best available IR precision in order: FP16-INT8, FP16, FP32.

    Raises:
        RuntimeError: if ``omz_downloader`` is not available or the download fails.
    """
    if importlib.util.find_spec("openvino") is None:
        raise RuntimeError(
            f"Task '{model_name}' is not in the Sama OMZ catalogue and "
            "'openvino-dev' is not installed.\n"
            "Install it with:  pip install openvino-dev[onnx,pytorch]\n"
            "Or add the model to the catalogue manually."
        )

    # omz_downloader may be a script or a module entry point
    omz_cmd = _find_omz_downloader()
    if omz_cmd is None:
        raise RuntimeError(
            f"Task '{model_name}' is not in the Sama catalogue and "
            "'omz_downloader' could not be located in the current environment.\n"
            "Ensure 'openvino-dev' is installed:  pip install openvino-dev"
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    cmd = [*omz_cmd, "--name", model_name, "--output_dir", str(output_dir)]
    logger.info("omz_downloader_cmd", cmd=" ".join(str(c) for c in cmd))

    result = subprocess.run(cmd, capture_output=True, text=True)  # noqa: S603
    if result.returncode != 0:
        raise RuntimeError(
            f"omz_downloader failed for '{model_name}':\n{result.stderr}"
        )

    # omz_downloader writes to: <output_dir>/intel/<model_name>/<precision>/
    # Try precisions from best to most compatible
    for precision in ("FP16-INT8", "FP16", "FP32"):
        candidate_xml = (
            output_dir / "intel" / model_name / precision / f"{model_name}.xml"
        )
        if candidate_xml.exists():
            logger.info(
                "omz_downloader_found",
                model=model_name,
                precision=precision,
                path=str(candidate_xml),
            )
            return candidate_xml

    raise RuntimeError(
        f"omz_downloader succeeded but no .xml found for '{model_name}' "
        f"under {output_dir / 'intel' / model_name}"
    )


def _find_omz_downloader() -> list[str] | None:
    """Return the command list to invoke omz_downloader, or None if not found."""
    # First try: console script on PATH
    import shutil  # noqa: PLC0415

    if shutil.which("omz_downloader"):
        return ["omz_downloader"]

    # Second try: python -m openvino.tools.downloader
    try:
        import openvino.tools.downloader  # noqa: F401, PLC0415
        return [sys.executable, "-m", "openvino.tools.downloader"]
    except ImportError:
        pass

    # Third try: omz_tools entry point
    try:
        import omz_tools.downloader  # noqa: F401, PLC0415
        return [sys.executable, "-m", "omz_tools.downloader"]
    except ImportError:
        pass

    return None


def _walk_nodes(nodes: list[BaseNode]) -> list[BaseNode]:
    """Return a flat list of all nodes, recursing into Branch paths."""
    result: list[BaseNode] = []
    for node in nodes:
        result.append(node)
        paths: list[list[BaseNode]] = getattr(node, "paths", [])
        for path in paths:
            result.extend(_walk_nodes(path))
    return result
