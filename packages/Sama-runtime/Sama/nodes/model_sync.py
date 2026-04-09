"""ModelSyncNode — poll a model registry manifest and hot-swap OVInferNode.

Polls a JSON manifest endpoint at a configurable interval.  When the
``version`` field changes, the node downloads the new IR and calls
:meth:`~Sama.nodes.infer.OVInferNode.reload` for a non-blocking hot-swap.

Expected manifest format::

    {
        "version": "20240101-001",
        "model_url": "https://registry.example.com/models/yolov8n.xml",
        "bin_url":   "https://registry.example.com/models/yolov8n.bin"
    }

Usage example::

    from Sama.nodes.model_sync import ModelSyncNode

    sync = ModelSyncNode(
        manifest_url="http://ground-station/api/models/latest",
        infer_node=infer,
        poll_interval=60.0,
        cache_dir=Path("/tmp/sync_cache"),
    )
    pipeline = Pipeline(nodes=[cam, infer, sync])
    pipeline.run()
"""

from __future__ import annotations

import asyncio
import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import structlog
from Sama_models.schemas import Message

from Sama.nodes.base import BaseNode

if TYPE_CHECKING:
    from Sama.nodes.infer import OVInferNode

logger = structlog.get_logger()

_DEFAULT_CACHE = Path.home() / ".Sama" / "sync"


class ModelSyncNode(BaseNode):
    """Poll a model registry and reload OVInferNode when a new version lands.

    Polling is done in a background asyncio task so the pipeline hot-path
    is not delayed.  :meth:`~Sama.nodes.infer.OVInferNode.reload` is
    non-blocking (compiles in a thread), so the pipeline continues with the
    old model during compilation and swaps atomically when ready.

    Usage example::

        sync = ModelSyncNode(
            manifest_url="http://gs-server/api/models/latest",
            infer_node=infer,
            poll_interval=30.0,
        )
    """

    name = "model-sync"

    def __init__(
        self,
        manifest_url: str,
        infer_node: OVInferNode,
        *,
        poll_interval: float = 60.0,
        cache_dir: Path | None = None,
        timeout: int = 10,
    ) -> None:
        self._manifest_url = manifest_url
        self._infer_node = infer_node
        self._poll_interval = poll_interval
        self._cache_dir = cache_dir or _DEFAULT_CACHE
        self._timeout = timeout

        self._current_version: str | None = None
        self._poll_task: asyncio.Task[None] | None = None

    async def setup(self) -> None:
        """Start the background polling task."""
        self._poll_task = asyncio.create_task(self._poll_loop())
        logger.info(
            "model_sync_started",
            url=self._manifest_url,
            interval=self._poll_interval,
        )

    async def teardown(self) -> None:
        """Cancel the background polling task."""
        if self._poll_task is not None:
            import contextlib  # noqa: PLC0415

            self._poll_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._poll_task
            self._poll_task = None

    async def process(self, msg: Message) -> Message | None:
        """Pass-through — sync happens in the background task.

        Usage example::

            result = await sync.process(msg)
        """
        return msg

    # ------------------------------------------------------------------
    # background polling
    # ------------------------------------------------------------------

    async def _poll_loop(self) -> None:
        while True:
            try:
                await self._check_and_reload()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("model_sync_poll_error", exc_info=exc)
            await asyncio.sleep(self._poll_interval)

    async def _check_and_reload(self) -> None:
        """Fetch manifest and reload infer_node if version changed."""
        loop = asyncio.get_event_loop()
        manifest = await loop.run_in_executor(None, self._fetch_manifest)
        if manifest is None:
            return

        version = str(manifest.get("version", ""))
        model_url = str(manifest.get("model_url", ""))
        bin_url = str(manifest.get("bin_url", ""))

        if not version or version == self._current_version:
            return

        logger.info(
            "model_sync_new_version",
            old=self._current_version,
            new=version,
            url=model_url,
        )

        xml_path = await loop.run_in_executor(
            None, self._download_model, version, model_url, bin_url
        )
        if xml_path is None:
            return

        self._current_version = version
        self._infer_node.reload(xml_path)
        logger.info("model_sync_reload_triggered", version=version)

    def _fetch_manifest(self) -> dict[str, Any] | None:
        try:
            with urllib.request.urlopen(self._manifest_url, timeout=self._timeout) as resp:
                return cast(dict[str, Any], json.loads(resp.read().decode()))
        except (urllib.error.URLError, json.JSONDecodeError, OSError) as exc:
            logger.debug("model_sync_fetch_failed", exc_info=exc)
            return None

    def _download_model(
        self, version: str, xml_url: str, bin_url: str
    ) -> Path | None:
        """Download XML and BIN into cache dir, return XML path."""
        if not xml_url:
            return None

        version_dir = self._cache_dir / version
        version_dir.mkdir(parents=True, exist_ok=True)

        xml_name = Path(xml_url).name or "model.xml"
        bin_name = Path(bin_url).name or "model.bin"
        xml_path = version_dir / xml_name
        bin_path = version_dir / bin_name

        if xml_path.exists() and bin_path.exists():
            logger.debug("model_sync_cache_hit", version=version)
            return xml_path

        try:
            self._fetch_file(xml_url, xml_path)
            if bin_url:
                self._fetch_file(bin_url, bin_path)
            else:
                bin_path.touch()
        except Exception as exc:
            logger.error("model_sync_download_failed", version=version, exc_info=exc)
            return None

        return xml_path

    def _fetch_file(self, url: str, dest: Path) -> None:
        import shutil  # noqa: PLC0415

        tmp = dest.with_suffix(".tmp")
        try:
            with urllib.request.urlopen(url, timeout=self._timeout) as resp, open(tmp, "wb") as fh:
                shutil.copyfileobj(resp, fh)
            tmp.replace(dest)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise
