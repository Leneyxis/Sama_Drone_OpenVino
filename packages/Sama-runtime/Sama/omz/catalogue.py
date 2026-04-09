"""OMZ task catalogue — loads and queries ``catalogue.yml``.

Usage example::

    from Sama.omz.catalogue import load_catalogue, select_candidate

    catalogue = load_catalogue()
    candidate = select_candidate(catalogue, task="person-detection", budget=budget)
    print(candidate.name, candidate.gflops, candidate.memory_mb)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from Sama_models.schemas import ResourceBudget

_CATALOGUE_PATH = Path(__file__).with_name("catalogue.yml")


@dataclass
class ModelCandidate:
    """A single model candidate entry from the catalogue.

    Usage example::

        c = ModelCandidate(name="person-detection-0202", gflops=0.786, ...)
    """

    name: str
    gflops: float
    memory_mb: float
    precision: str
    input_shape: list[int]
    url_xml: str
    url_bin: str
    sha256_xml: str
    sha256_bin: str
    config: str


@dataclass
class TaskEntry:
    """All candidates for a single task, ordered by ascending GFLOPS.

    Usage example::

        entry = TaskEntry(description="Detect persons", candidates=[...])
        best = entry.select(budget)
    """

    description: str
    candidates: list[ModelCandidate] = field(default_factory=list)

    def select(self, budget: ResourceBudget) -> ModelCandidate | None:
        """Return the heaviest candidate that fits *budget*.

        Selects the *best quality* model within the resource budget by
        iterating candidates from heaviest to lightest.

        Usage example::

            candidate = entry.select(ResourceBudget(max_memory_mb=512, max_gflops=2.0))
        """
        # Candidates are sorted lightest-first; iterate heaviest-first
        for candidate in reversed(self.candidates):
            if (
                candidate.memory_mb <= budget.max_memory_mb
                and candidate.gflops <= budget.max_gflops
            ):
                return candidate
        # If nothing fits, return the lightest available
        return self.candidates[0] if self.candidates else None


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------


def load_catalogue(path: Path | None = None) -> dict[str, TaskEntry]:
    """Parse the catalogue YAML and return a mapping from task name → TaskEntry.

    Usage example::

        cat = load_catalogue()
        print(list(cat.keys()))  # ['person-detection', 'vehicle-detection', ...]
    """
    catalogue_path = path or _CATALOGUE_PATH
    with open(catalogue_path) as fh:
        data: dict[str, Any] = yaml.safe_load(fh)

    tasks: dict[str, TaskEntry] = {}
    for task_name, task_data in data.get("tasks", {}).items():
        candidates = [
            ModelCandidate(
                name=c["name"],
                gflops=float(c["gflops"]),
                memory_mb=float(c["memory_mb"]),
                precision=str(c.get("precision", "FP16")),
                input_shape=list(c.get("input_shape", [1, 3, 256, 256])),
                url_xml=str(c.get("url_xml", "")),
                url_bin=str(c.get("url_bin", "")),
                sha256_xml=str(c.get("sha256_xml", "")),
                sha256_bin=str(c.get("sha256_bin", "")),
                config=str(c.get("config", c["name"])),
            )
            for c in task_data.get("candidates", [])
        ]
        tasks[task_name] = TaskEntry(
            description=str(task_data.get("description", "")),
            candidates=candidates,
        )
    return tasks


def select_candidate(
    catalogue: dict[str, TaskEntry],
    task: str,
    budget: ResourceBudget | None = None,
) -> ModelCandidate:
    """Convenience wrapper: look up *task* and select best candidate for *budget*.

    Raises:
        KeyError: if *task* is not in the catalogue.
        ValueError: if the task has no candidates.

    Usage example::

        candidate = select_candidate(catalogue, "person-detection", budget)
    """
    if task not in catalogue:
        raise KeyError(f"Task '{task}' not found in OMZ catalogue. "
                       f"Available: {list(catalogue.keys())}")
    entry = catalogue[task]
    if not entry.candidates:
        raise ValueError(f"Task '{task}' has no catalogue candidates.")
    b = budget or ResourceBudget()
    result = entry.select(b)
    if result is None:
        raise ValueError(f"No candidate fits budget {b} for task '{task}'.")
    return result
