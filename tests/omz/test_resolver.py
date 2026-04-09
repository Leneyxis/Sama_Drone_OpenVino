"""Tests for OMZ catalogue, downloader, and resolver."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from Sama.omz.catalogue import (
    ModelCandidate,
    TaskEntry,
    load_catalogue,
    select_candidate,
)
from Sama.omz.downloader import OMZDownloader, _sha256
from Sama.omz.resolver import OMZResolver, _walk_nodes, candidate_from_urls
from Sama_models.schemas import ResourceBudget

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_candidate(
    name: str = "test-model",
    gflops: float = 1.0,
    memory_mb: float = 10.0,
    url_xml: str = "https://example.com/model.xml",
    url_bin: str = "https://example.com/model.bin",
    sha256_xml: str = "",
    sha256_bin: str = "",
) -> ModelCandidate:
    return ModelCandidate(
        name=name,
        gflops=gflops,
        memory_mb=memory_mb,
        precision="INT8",
        input_shape=[1, 3, 256, 256],
        url_xml=url_xml,
        url_bin=url_bin,
        sha256_xml=sha256_xml,
        sha256_bin=sha256_bin,
        config=name,
    )


# ---------------------------------------------------------------------------
# Catalogue tests
# ---------------------------------------------------------------------------


def test_load_catalogue_returns_known_tasks() -> None:
    """load_catalogue() should include the standard OMZ tasks."""
    catalogue = load_catalogue()
    for task in ("person-detection", "vehicle-detection", "face-detection", "depth-estimation"):
        assert task in catalogue, f"Missing task: {task}"


def test_task_entry_has_candidates() -> None:
    catalogue = load_catalogue()
    for task_name, entry in catalogue.items():
        assert len(entry.candidates) >= 1, f"Task '{task_name}' has no candidates"


def test_select_candidate_picks_heaviest_within_budget() -> None:
    """select_candidate picks the heaviest model that fits the budget."""
    light = _make_candidate("light", gflops=0.5, memory_mb=5.0)
    heavy = _make_candidate("heavy", gflops=3.0, memory_mb=20.0)
    entry = TaskEntry(description="test", candidates=[light, heavy])

    budget_tight = ResourceBudget(max_gflops=1.0, max_memory_mb=512.0)
    result_tight = entry.select(budget_tight)
    assert result_tight is not None
    assert result_tight.name == "light"

    budget_wide = ResourceBudget(max_gflops=10.0, max_memory_mb=512.0)
    result_wide = entry.select(budget_wide)
    assert result_wide is not None
    assert result_wide.name == "heavy"


def test_select_candidate_returns_lightest_when_nothing_fits() -> None:
    """When no candidate fits budget, return the lightest available."""
    heavy = _make_candidate("heavy", gflops=99.0, memory_mb=9999.0)
    entry = TaskEntry(description="test", candidates=[heavy])
    budget = ResourceBudget(max_gflops=0.1, max_memory_mb=1.0)
    result = entry.select(budget)
    assert result is not None
    assert result.name == "heavy"


def test_select_candidate_raises_on_unknown_task() -> None:
    catalogue = load_catalogue()
    with pytest.raises(KeyError, match="not found"):
        select_candidate(catalogue, "nonexistent-task")


def test_select_candidate_uses_budget() -> None:
    catalogue = load_catalogue()
    # With a very tight budget (0.5 GFLOPS) the lightest person-detection model should be picked
    tight = ResourceBudget(max_gflops=0.5, max_memory_mb=512.0)
    candidate = select_candidate(catalogue, "person-detection", tight)
    # Should be the lightest (0.786 GFLOPS), even if it slightly exceeds — fallback to lightest
    assert candidate.name in ("person-detection-0202", "person-detection-0301")


# ---------------------------------------------------------------------------
# Downloader tests
# ---------------------------------------------------------------------------


def test_downloader_cache_hit_skips_download(tmp_path: Path) -> None:
    """is_cached() and download() should skip fetching if files exist."""
    candidate = _make_candidate(
        url_xml="https://example.com/model.xml",
        url_bin="https://example.com/model.bin",
    )
    model_dir = tmp_path / candidate.name / candidate.precision
    model_dir.mkdir(parents=True)
    (model_dir / "model.xml").write_text("<net/>")
    (model_dir / "model.bin").write_bytes(b"")

    dl = OMZDownloader(cache_dir=tmp_path)
    assert dl.is_cached(candidate)

    xml_path = dl.download(candidate)
    assert xml_path.exists()
    assert xml_path.name == "model.xml"


def test_downloader_writes_files(tmp_path: Path) -> None:
    """download() should fetch files from the CDN and write to cache."""
    candidate = _make_candidate(
        url_xml="https://example.com/a.xml",
        url_bin="https://example.com/a.bin",
    )
    dl = OMZDownloader(cache_dir=tmp_path)

    xml_content = b"<net/>"
    bin_content = b"\x00\x01\x02"

    def fake_urlopen(url: str, timeout: int = 30) -> MagicMock:
        content = xml_content if url.endswith(".xml") else bin_content
        m = MagicMock()
        m.__enter__ = lambda s: s
        m.__exit__ = MagicMock(return_value=False)
        m.read = MagicMock(side_effect=[content, b""])
        return m

    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
        xml_path = dl.download(candidate)

    assert xml_path.exists()
    assert xml_path.read_bytes() == xml_content


def test_downloader_sha256_mismatch_raises(tmp_path: Path) -> None:
    """download() should raise RuntimeError on SHA-256 mismatch."""
    candidate = _make_candidate(
        url_xml="https://example.com/b.xml",
        url_bin="https://example.com/b.bin",
        sha256_xml="aaaa",
        sha256_bin="",
    )
    dl = OMZDownloader(cache_dir=tmp_path)

    def fake_urlopen(url: str, timeout: int = 30) -> MagicMock:
        m = MagicMock()
        m.__enter__ = lambda s: s
        m.__exit__ = MagicMock(return_value=False)
        m.read = MagicMock(side_effect=[b"<net/>", b""])
        return m

    with patch("urllib.request.urlopen", side_effect=fake_urlopen), pytest.raises(
        RuntimeError, match="SHA-256 mismatch"
    ):
        dl.download(candidate)


def test_sha256_helper(tmp_path: Path) -> None:
    f = tmp_path / "data.bin"
    f.write_bytes(b"hello world")
    import hashlib
    expected = hashlib.sha256(b"hello world").hexdigest()
    assert _sha256(f) == expected


# ---------------------------------------------------------------------------
# Resolver tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_resolver_sets_resolved_model_path(tmp_path: Path) -> None:
    """OMZResolver should set _resolved_model_path on OVInferNode with task=."""
    pytest.importorskip("openvino")
    from Sama.nodes.infer import OVInferNode
    from Sama.postprocessors.omz_person_det import OMZPersonDetPostprocessor

    xml_path = tmp_path / "person-detection-0202.xml"
    xml_path.write_text("<net/>")

    mock_dl = MagicMock()
    mock_dl.download.return_value = xml_path

    node = OVInferNode(
        task="person-detection",
        postprocessor=OMZPersonDetPostprocessor(),
    )

    pipeline_mock = MagicMock()
    pipeline_mock.nodes = [node]
    pipeline_mock.budget = ResourceBudget()

    resolver = OMZResolver(downloader=mock_dl)
    await resolver.on_pipeline_start(pipeline_mock)

    assert node._resolved_model_path == xml_path
    mock_dl.download.assert_called_once()


@pytest.mark.asyncio
async def test_resolver_strategy1_local_model_path(tmp_path: Path) -> None:
    """Strategy 1: node.model= path is set → _resolved_model_path gets that path, no download."""
    from Sama.nodes.infer import OVInferNode
    from Sama.postprocessors.omz_person_det import OMZPersonDetPostprocessor

    local_xml = tmp_path / "my_model.xml"
    local_xml.write_text("<net/>")

    node = OVInferNode(
        model=str(local_xml),
        postprocessor=OMZPersonDetPostprocessor(),
    )

    mock_dl = MagicMock()
    pipeline_mock = MagicMock()
    pipeline_mock.nodes = [node]
    pipeline_mock.budget = ResourceBudget()

    resolver = OMZResolver(downloader=mock_dl)
    await resolver.on_pipeline_start(pipeline_mock)

    mock_dl.download.assert_not_called()
    assert node._resolved_model_path == local_xml


@pytest.mark.asyncio
async def test_resolver_strategy2_url_override(tmp_path: Path) -> None:
    """Strategy 2: model_url_xml/bin → downloads from those URLs, no catalogue lookup."""
    from Sama.nodes.infer import OVInferNode
    from Sama.postprocessors.omz_person_det import OMZPersonDetPostprocessor

    fake_xml = tmp_path / "custom-model" / "FP16" / "custom-model.xml"
    fake_xml.parent.mkdir(parents=True)
    fake_xml.write_text("<net/>")

    node = OVInferNode(
        model_url_xml="https://example.com/custom-model.xml",
        model_url_bin="https://example.com/custom-model.bin",
        postprocessor=OMZPersonDetPostprocessor(),
    )

    mock_dl = MagicMock()
    mock_dl.download.return_value = fake_xml

    pipeline_mock = MagicMock()
    pipeline_mock.nodes = [node]
    pipeline_mock.budget = ResourceBudget()

    resolver = OMZResolver(downloader=mock_dl)
    await resolver.on_pipeline_start(pipeline_mock)

    mock_dl.download.assert_called_once()
    called_candidate: ModelCandidate = mock_dl.download.call_args[0][0]
    assert called_candidate.url_xml == "https://example.com/custom-model.xml"
    assert called_candidate.url_bin == "https://example.com/custom-model.bin"
    assert node._resolved_model_path == fake_xml


@pytest.mark.asyncio
async def test_resolver_strategy4_omzdev_fallback(tmp_path: Path) -> None:
    """Strategy 4: task not in catalogue → _try_omz_downloader is called."""
    from Sama.nodes.infer import OVInferNode
    from Sama.postprocessors.omz_person_det import OMZPersonDetPostprocessor

    fake_xml = tmp_path / "intel" / "action-recognition-0001" / "FP16-INT8" / "action-recognition-0001.xml"
    fake_xml.parent.mkdir(parents=True)
    fake_xml.write_text("<net/>")

    node = OVInferNode(
        task="action-recognition-0001",
        postprocessor=OMZPersonDetPostprocessor(),
    )

    mock_dl = MagicMock()
    pipeline_mock = MagicMock()
    pipeline_mock.nodes = [node]
    pipeline_mock.budget = ResourceBudget()

    resolver = OMZResolver(downloader=mock_dl)

    with patch("Sama.omz.resolver._try_omz_downloader", return_value=fake_xml) as mock_fallback:
        await resolver.on_pipeline_start(pipeline_mock)

    assert mock_fallback.call_count == 1
    call_args = mock_fallback.call_args
    assert call_args[0][0] == "action-recognition-0001"   # first positional = model name
    assert isinstance(call_args[0][1], Path)               # second positional = cache dir Path
    mock_dl.download.assert_not_called()
    assert node._resolved_model_path == fake_xml


@pytest.mark.asyncio
async def test_resolver_strategy4_raises_when_omzdev_missing(tmp_path: Path) -> None:
    """Strategy 4: if openvino-dev is absent, a clear RuntimeError is raised."""
    from Sama.nodes.infer import OVInferNode
    from Sama.postprocessors.omz_person_det import OMZPersonDetPostprocessor

    node = OVInferNode(
        task="totally-unknown-model-xyz",
        postprocessor=OMZPersonDetPostprocessor(),
    )

    mock_dl = MagicMock()
    pipeline_mock = MagicMock()
    pipeline_mock.nodes = [node]
    pipeline_mock.budget = ResourceBudget()

    resolver = OMZResolver(downloader=mock_dl)

    def _fake_fallback(name: str, out: Path) -> Path:
        raise RuntimeError(f"Task '{name}' is not in the Sama OMZ catalogue and 'openvino-dev' is not installed.")

    with patch("Sama.omz.resolver._try_omz_downloader", side_effect=_fake_fallback):
        with pytest.raises(RuntimeError, match="not in the Sama OMZ catalogue"):
            await resolver.on_pipeline_start(pipeline_mock)


def test_walk_nodes_flat() -> None:
    """_walk_nodes returns all nodes in a flat list."""
    from Sama.nodes.base import BaseNode
    from Sama_models.schemas import Message

    class DummyNode(BaseNode):
        name = "dummy"

        async def process(self, msg: Message) -> Message | None:
            return msg

    nodes = [DummyNode(), DummyNode()]
    result = _walk_nodes(nodes)
    assert len(result) == 2


@pytest.mark.asyncio
async def test_resolver_picks_correct_candidate_under_budget(tmp_path: Path) -> None:
    """Resolver should pass node.budget to catalogue select and pick accordingly."""
    from Sama.nodes.infer import OVInferNode
    from Sama.postprocessors.omz_person_det import OMZPersonDetPostprocessor

    xml_path = tmp_path / "person-detection-0202.xml"
    xml_path.write_text("<net/>")

    captured: list[Any] = []

    def fake_download(candidate: ModelCandidate) -> Path:
        captured.append(candidate)
        return xml_path

    mock_dl = MagicMock()
    mock_dl.download.side_effect = fake_download

    # Very tight budget: only 0202 (0.786 GFLOPS, 8MB) should fit
    tight_budget = ResourceBudget(max_gflops=1.0, max_memory_mb=10.0)
    node = OVInferNode(
        task="person-detection",
        postprocessor=OMZPersonDetPostprocessor(),
        budget=tight_budget,
    )

    pipeline_mock = MagicMock()
    pipeline_mock.nodes = [node]
    pipeline_mock.budget = ResourceBudget()

    resolver = OMZResolver(downloader=mock_dl)
    await resolver.on_pipeline_start(pipeline_mock)

    assert len(captured) == 1
    assert captured[0].name == "person-detection-0202"


# ---------------------------------------------------------------------------
# OVInferNode validation
# ---------------------------------------------------------------------------


def test_ovinfernode_url_xml_without_bin_raises() -> None:
    """model_url_xml without model_url_bin must raise ValueError."""
    from Sama.nodes.infer import OVInferNode
    from Sama.postprocessors.omz_person_det import OMZPersonDetPostprocessor

    with pytest.raises(ValueError, match="model_url_bin is required"):
        OVInferNode(
            model_url_xml="https://example.com/model.xml",
            postprocessor=OMZPersonDetPostprocessor(),
        )


def test_ovinfernode_url_bin_without_xml_raises() -> None:
    """model_url_bin without model_url_xml must raise ValueError."""
    from Sama.nodes.infer import OVInferNode
    from Sama.postprocessors.omz_person_det import OMZPersonDetPostprocessor

    with pytest.raises(ValueError, match="model_url_xml is required"):
        OVInferNode(
            model_url_bin="https://example.com/model.bin",
            postprocessor=OMZPersonDetPostprocessor(),
        )


def test_ovinfernode_both_urls_accepted() -> None:
    """Both model_url_xml and model_url_bin together must not raise."""
    from Sama.nodes.infer import OVInferNode
    from Sama.postprocessors.omz_person_det import OMZPersonDetPostprocessor

    node = OVInferNode(
        model_url_xml="https://example.com/model.xml",
        model_url_bin="https://example.com/model.bin",
        postprocessor=OMZPersonDetPostprocessor(),
    )
    assert node.model_url_xml == "https://example.com/model.xml"
    assert node.model_url_bin == "https://example.com/model.bin"


# ---------------------------------------------------------------------------
# candidate_from_urls utility
# ---------------------------------------------------------------------------


def test_candidate_from_urls_defaults() -> None:
    """candidate_from_urls should infer name from URL stem when name not given."""
    c = candidate_from_urls(
        url_xml="https://example.com/my-custom-model.xml",
        url_bin="https://example.com/my-custom-model.bin",
    )
    assert c.name == "my-custom-model"
    assert c.url_xml == "https://example.com/my-custom-model.xml"
    assert c.url_bin == "https://example.com/my-custom-model.bin"
    assert c.sha256_xml == ""
    assert c.sha256_bin == ""


def test_candidate_from_urls_explicit_name() -> None:
    c = candidate_from_urls(
        url_xml="https://example.com/model.xml",
        url_bin="https://example.com/model.bin",
        name="override-name",
        gflops=2.5,
        memory_mb=32.0,
        precision="FP16",
    )
    assert c.name == "override-name"
    assert c.gflops == 2.5
    assert c.memory_mb == 32.0
    assert c.precision == "FP16"


def test_candidate_from_urls_is_downloadable(tmp_path: Path) -> None:
    """A candidate built by candidate_from_urls should work with OMZDownloader."""
    c = candidate_from_urls(
        url_xml="https://example.com/mymodel.xml",
        url_bin="https://example.com/mymodel.bin",
        name="mymodel",
    )
    dl = OMZDownloader(cache_dir=tmp_path)

    xml_content = b"<net/>"
    bin_content = b"\x00\x01"

    def fake_urlopen(url: str, timeout: int = 30) -> MagicMock:
        content = xml_content if url.endswith(".xml") else bin_content
        m = MagicMock()
        m.__enter__ = lambda s: s
        m.__exit__ = MagicMock(return_value=False)
        m.read = MagicMock(side_effect=[content, b""])
        return m

    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
        xml_path = dl.download(c)

    assert xml_path.exists()
    assert xml_path.read_bytes() == xml_content


# ---------------------------------------------------------------------------
# Catalogue completeness
# ---------------------------------------------------------------------------


def test_all_catalogue_tasks_have_two_or_more_candidates_or_documented_reason() -> None:
    """Tasks with only 1 candidate are acceptable only for specific tasks."""
    single_candidate_allowed = {"human-pose-estimation", "depth-estimation"}
    catalogue = load_catalogue()
    for task_name, entry in catalogue.items():
        if task_name in single_candidate_allowed:
            continue
        assert len(entry.candidates) >= 2, (
            f"Task '{task_name}' has only {len(entry.candidates)} candidate — "
            "budget selection is meaningless with a single model. "
            "Add a second candidate or add to single_candidate_allowed."
        )
