"""Scaffold smoke tests: every layer package imports cleanly on CPU."""

import importlib
from pathlib import Path

import pytest

import raccord

LAYERS = [
    "raccord.core",
    "raccord.world",
    "raccord.compile",
    "raccord.adapters",
    "raccord.orchestrate",
    "raccord.lint",
    "raccord.report",
    "raccord.cli",
]


def test_version() -> None:
    assert raccord.__version__ == "0.1.0"


@pytest.mark.parametrize("module", LAYERS)
def test_layer_imports(module: str) -> None:
    importlib.import_module(module)


def test_tmp_project_is_an_empty_directory(tmp_project: Path) -> None:
    assert tmp_project.is_dir()
    assert not any(tmp_project.iterdir())
