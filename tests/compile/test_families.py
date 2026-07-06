"""M8 acceptance 2 + 3: one world, several model families.

Family data (capabilities, identity templates, thresholds) changes HOW a
shot is conditioned, never WHAT the world says: entities, states, versions,
and seeds are family-independent.
"""

from pathlib import Path

import pytest

from raccord.compile.bundle import bundle_hash, compile_bundle
from raccord.compile.defaults import load_family_defaults
from raccord.compile.models import ConditioningBundle
from raccord.core.errors import RaccordError
from raccord.core.ids import BlobRef, content_id
from raccord.core.storypos import StoryPos
from raccord.world.blobstore import BlobStore
from raccord.world.store import TakeRecord
from raccord.world.view import WorldSnapshot
from tests.compile.fakes import (
    FakeFrameExtractor,
    checkpoint_row,
    entity_snapshot,
    lora_row,
    make_shot,
    ref_hash,
    snapshot_for,
)
from tests.world.fakes import character_descriptor

POS = StoryPos(4, 2)


def _world() -> WorldSnapshot:
    elena = entity_snapshot(
        "e1",
        "Elena",
        character_descriptor(),
        [
            (ref_hash("front"), "front"),
            (ref_hash("three_quarter"), "three_quarter"),
            (ref_hash("detail"), "detail"),
            (ref_hash("full"), "full_body"),
        ],
    )
    return snapshot_for([elena], POS)


def _compile(family: str, attempt: int = 0) -> ConditioningBundle:
    defaults = load_family_defaults(family)
    return compile_bundle(
        project_id="demo",
        shot=make_shot(["e1"], POS),
        world=_world(),
        profile=defaults.capabilities,
        defaults=defaults,
        registry=(checkpoint_row(family=family), lora_row("e1", family=family)),
        attempt=attempt,
    )


def test_reference_budgets_respected_per_family() -> None:
    wan, ltx2 = _compile("wan2.x"), _compile("ltx2")
    assert len(wan.references) == load_family_defaults("wan2.x").capabilities.reference_budget
    assert len(ltx2.references) == load_family_defaults("ltx2").capabilities.reference_budget
    assert len(wan.references) != len(ltx2.references)
    # the smaller budget selects a prefix of the same deterministic ranking
    assert set(ltx2.references) <= set(wan.references)


def test_identity_blocks_are_family_templated() -> None:
    wan, ltx2 = _compile("wan2.x"), _compile("ltx2")
    assert wan.identity_blocks != ltx2.identity_blocks
    for block_pair in zip(wan.identity_blocks, ltx2.identity_blocks, strict=True):
        assert all("Elena" in block for block in block_pair)


def test_world_semantics_identical_across_families() -> None:
    wan, ltx2 = _compile("wan2.x"), _compile("ltx2")
    assert wan.story_pos == ltx2.story_pos
    assert wan.world_version == ltx2.world_version
    # the seed derives from project/shot/states/attempt only (I7): the same
    # shot renders from the same seed on every family
    assert wan.seed == ltx2.seed
    # same models pinned, family label aside
    assert [(p.role, p.name, p.content_hash) for p in wan.adapters] == [
        (p.role, p.name, p.content_hash) for p in ltx2.adapters
    ]


def test_per_family_bundle_hashes_stable_under_repetition() -> None:
    hashes = {}
    for family in ("wan2.x", "ltx2", "hunyuan"):
        first, second = bundle_hash(_compile(family)), bundle_hash(_compile(family))
        assert first == second, f"{family} bundle hash unstable"
        hashes[family] = first
    assert len(set(hashes.values())) == 3, "families must not collide on bundle hashes"


def test_family_thresholds_ship_separately() -> None:
    wan = load_family_defaults("wan2.x").thresholds
    ltx2 = load_family_defaults("ltx2").thresholds
    hunyuan = load_family_defaults("hunyuan").thresholds
    assert set(wan) == set(ltx2) == set(hunyuan)  # same check vocabulary
    assert (wan, ltx2, hunyuan) != (wan, wan, wan)  # but per-family values


def test_chained_shot_on_i2v_incapable_family_is_a_compile_error(tmp_path: Path) -> None:
    """Acceptance 3: hunyuan cannot chain — loud compile-time error, no silent drop."""
    parent_video = b"parent-video-bytes"
    defaults = load_family_defaults("hunyuan")
    assert not defaults.capabilities.supports_i2v
    parent = TakeRecord(
        take_id="take-parent",
        shot_id="shot-0",
        manifest={},
        output_blob=BlobRef(content_id(parent_video)),
    )
    with pytest.raises(RaccordError, match="hunyuan.*does not support I2V"):
        compile_bundle(
            project_id="demo",
            shot=make_shot(["e1"], POS, parent_shot="shot-0"),
            world=_world(),
            profile=defaults.capabilities,
            defaults=defaults,
            registry=(checkpoint_row(family="hunyuan"),),
            attempt=0,
            blobs=BlobStore(tmp_path),
            parent_take=parent,
            parent_video=parent_video,
            frame_extractor=FakeFrameExtractor(),
            frame_scorer=None,
        )
