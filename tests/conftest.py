"""Shared fixtures. Tests require NO GPU and NO network (I5)."""

from pathlib import Path

import pytest


@pytest.fixture()
def tmp_project(tmp_path: Path) -> Path:
    """An isolated, throwaway project root.

    M1 will extend this to open a WorldStore (in-memory SQLite) rooted here;
    until then it is just an empty directory that vanishes after the test.
    """
    root = tmp_path / "project"
    root.mkdir()
    return root
