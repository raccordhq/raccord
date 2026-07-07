"""Fixture projects for the raccord.api facade tests (M10)."""

from pathlib import Path

import pytest

from raccord.core.config import ProjectConfig, write_config
from raccord.core.ids import new_ulid
from raccord.world.store import WorldStore
from tests.world.fakes import character_descriptor


def init_project(root: Path) -> ProjectConfig:
    """Initialize a raccord project like ``raccord init`` does."""
    root.mkdir(parents=True, exist_ok=True)
    with WorldStore(root):
        pass  # creates .raccord/world.db at the latest schema
    config = ProjectConfig(project_id=new_ulid())
    write_config(root, config)
    return config


def seed_renderable_shot(root: Path) -> str:
    """One character with a reference pack and one close shot at 1.1.

    Reference bytes match tests/ui's renderable fixture: the fake backend
    paints faces from these exact bytes, and this pack verifies to ``pass``.
    Embeddings and the fake checkpoint pin are left to the facade
    (``open_project`` registers the pin, the render path refreshes
    embeddings) — the seeding a real user would do by CLI.
    """
    with WorldStore(root) as store:
        elena = store.create_entity("Elena", character_descriptor())
        state = store.state_id(elena, "default")
        store.add_reference(elena, state, b"drift-elena-front", "front")
        store.add_reference(elena, state, b"drift-elena-detail-43", "detail")
        return store.add_shot("1.1", [elena], "close")


@pytest.fixture()
def api_project(tmp_path: Path) -> Path:
    """An initialized (but unseeded) project root."""
    root = tmp_path / "project"
    init_project(root)
    return root
