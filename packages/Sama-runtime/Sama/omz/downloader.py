"""OMZ model downloader — fetch IR files from CDN, verify SHA-256, cache locally.

Downloaded models are cached under ``~/.Sama/omz/<model_name>/<precision>/``.
Subsequent calls with the same model return the cached path immediately.

Usage example::

    from Sama.omz.downloader import OMZDownloader
    from Sama.omz.catalogue import load_catalogue, select_candidate

    downloader = OMZDownloader()
    catalogue = load_catalogue()
    candidate = select_candidate(catalogue, "person-detection")
    xml_path = downloader.download(candidate)
    print(xml_path)  # ~/.Sama/omz/person-detection-0202/INT8/person-detection-0202.xml
"""

from __future__ import annotations

import hashlib
import shutil
import urllib.error
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING

import structlog

if TYPE_CHECKING:
    from Sama.omz.catalogue import ModelCandidate

logger = structlog.get_logger()

_OMZ_CACHE_DIR = Path.home() / ".Sama" / "omz"


class OMZDownloader:
    """Download and cache OMZ IR files from the Intel CDN.

    Checksums in the catalogue are optional (empty string = skip verification).
    When a SHA-256 is provided, the downloaded file is verified before caching.

    Usage example::

        dl = OMZDownloader(cache_dir=Path("/tmp/omz_cache"))
        xml_path = dl.download(candidate)
    """

    def __init__(self, cache_dir: Path | None = None) -> None:
        self._cache_dir = cache_dir or _OMZ_CACHE_DIR

    def download(self, candidate: ModelCandidate) -> Path:
        """Return the local path to the model's ``.xml`` file.

        Downloads the ``.xml`` and ``.bin`` if not already cached.

        Args:
            candidate: A :class:`~Sama.omz.catalogue.ModelCandidate` entry.

        Returns:
            Path to the local ``.xml`` file.

        Raises:
            RuntimeError: If the download fails or a checksum mismatch occurs.

        Usage example::

            xml_path = downloader.download(candidate)
        """
        model_dir = (
            self._cache_dir / candidate.name / candidate.precision
        )
        xml_stem = Path(candidate.url_xml).name
        bin_stem = Path(candidate.url_bin).name
        xml_path = model_dir / xml_stem
        bin_path = model_dir / bin_stem

        if xml_path.exists() and bin_path.exists():
            logger.debug(
                "omz_cache_hit",
                model=candidate.name,
                xml=str(xml_path),
            )
            return xml_path

        model_dir.mkdir(parents=True, exist_ok=True)

        self._fetch(candidate.url_xml, xml_path, candidate.sha256_xml)
        self._fetch(candidate.url_bin, bin_path, candidate.sha256_bin)

        logger.info(
            "omz_downloaded",
            model=candidate.name,
            xml=str(xml_path),
        )
        return xml_path

    def is_cached(self, candidate: ModelCandidate) -> bool:
        """Return True if both .xml and .bin are present in the local cache.

        Usage example::

            if downloader.is_cached(candidate):
                print("Already downloaded")
        """
        model_dir = self._cache_dir / candidate.name / candidate.precision
        xml_path = model_dir / Path(candidate.url_xml).name
        bin_path = model_dir / Path(candidate.url_bin).name
        return xml_path.exists() and bin_path.exists()

    # ------------------------------------------------------------------
    # private helpers
    # ------------------------------------------------------------------

    def _fetch(self, url: str, dest: Path, expected_sha256: str) -> None:
        """Download *url* to *dest* and verify SHA-256 if *expected_sha256* given."""
        if not url:
            dest.touch()
            return

        logger.info("omz_fetching", url=url, dest=str(dest))
        tmp = dest.with_suffix(".tmp")
        try:
            with urllib.request.urlopen(url, timeout=120) as resp, open(tmp, "wb") as fh:
                shutil.copyfileobj(resp, fh)
        except (urllib.error.URLError, OSError) as exc:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"Failed to download {url}: {exc}") from exc

        if expected_sha256:
            actual = _sha256(tmp)
            if actual != expected_sha256:
                tmp.unlink(missing_ok=True)
                raise RuntimeError(
                    f"SHA-256 mismatch for {url}\n"
                    f"  expected: {expected_sha256}\n"
                    f"  actual:   {actual}"
                )

        tmp.replace(dest)


def _sha256(path: Path) -> str:
    """Compute hex SHA-256 of *path*."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
