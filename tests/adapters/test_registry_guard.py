"""M8 acceptance 4: adapters refuse unpinned / hash-mismatched models (I2).

Bundles compiled through the CLI can only reference registered models, so
this guard protects the other paths: rerendering a take whose manifest
predates a registry change, and direct API misuse.
"""

from pathlib import Path

import pytest

from raccord.adapters.comfyui import ComfyUIAdapter
from raccord.adapters.fake_backend import FakeBackend
from raccord.compile.bundle import compile_bundle
from raccord.compile.defaults import load_family_defaults
from raccord.compile.models import ConditioningBundle
from raccord.core.errors import ModelHashMismatchError, UnpinnedModelError
from raccord.core.storypos import StoryPos
from raccord.world.blobstore import BlobStore
from tests.adapters.fakes import FakeComfyClient
from tests.compile.fakes import (
    checkpoint_row,
    entity_snapshot,
    lora_row,
    make_shot,
    ref_hash,
    snapshot_for,
)
from tests.world.fakes import character_descriptor


def _bundle(family: str = "wan2.x") -> ConditioningBundle:
    pos = StoryPos(4, 2)
    elena = entity_snapshot("e1", "Elena", character_descriptor(), [(ref_hash("front"), "front")])
    defaults = load_family_defaults(family)
    return compile_bundle(
        project_id="demo",
        shot=make_shot(["e1"], pos),
        world=snapshot_for([elena], pos),
        profile=defaults.capabilities,
        defaults=defaults,
        registry=(checkpoint_row(family=family), lora_row("e1", family=family)),
        attempt=0,
    )


def test_fully_pinned_bundle_lowers() -> None:
    adapter = ComfyUIAdapter(FakeComfyClient(), pinned=(checkpoint_row(), lora_row("e1")))
    assert adapter.lower(_bundle()).template_id == "wan_t2v"


def test_unpinned_model_refused_with_actionable_message() -> None:
    adapter = ComfyUIAdapter(FakeComfyClient(), pinned=(checkpoint_row(),))  # lora missing
    with pytest.raises(UnpinnedModelError, match=r"identity-lora.*raccord model scan"):
        adapter.lower(_bundle())


def test_nothing_pinned_refuses_everything() -> None:
    adapter = ComfyUIAdapter(FakeComfyClient())
    with pytest.raises(UnpinnedModelError):
        adapter.lower(_bundle())


def test_hash_mismatch_refused() -> None:
    drifted = checkpoint_row(content_hash="f" * 64)
    adapter = ComfyUIAdapter(FakeComfyClient(), pinned=(drifted, lora_row("e1")))
    with pytest.raises(ModelHashMismatchError, match="wan-base"):
        adapter.lower(_bundle())


def test_fake_backend_validates_when_pinned_given(tmp_path: Path) -> None:
    backend = FakeBackend(BlobStore(tmp_path), pinned=())
    with pytest.raises(UnpinnedModelError):
        backend.lower(_bundle())


def test_fake_backend_skips_validation_without_pins(tmp_path: Path) -> None:
    # direct construction (tests, fixtures) keeps working without a registry;
    # the CLI always wires the project registry in
    backend = FakeBackend(BlobStore(tmp_path))
    job = backend.lower(_bundle().model_copy(update={"references": ()}))  # no blobs needed
    assert job.template_id == "fake-synthetic"
