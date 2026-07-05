"""Shared fixtures. Tests require NO GPU and NO network (I5)."""

from collections.abc import Iterator
from pathlib import Path

import pytest

from raccord.world.store import WorldStore


@pytest.fixture()
def tmp_project(tmp_path: Path) -> Path:
    """An isolated, throwaway project root directory."""
    root = tmp_path / "project"
    root.mkdir()
    return root


@pytest.fixture()
def store(tmp_project: Path) -> Iterator[WorldStore]:
    """A WorldStore rooted at the throwaway project (closed after the test)."""
    with WorldStore(tmp_project) as world_store:
        yield world_store
