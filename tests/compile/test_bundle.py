"""Acceptance 1: bundle determinism and hash sensitivity (hypothesis, I2)."""

import dataclasses
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from raccord.compile.bundle import bundle_hash, compile_bundle
from raccord.compile.contract import build_contract
from raccord.compile.defaults import load_family_defaults
from raccord.compile.models import ConditioningBundle
from raccord.core.errors import DuplicateError, MissingModelError, RaccordError
from raccord.core.ids import BlobRef, content_id
from raccord.core.storypos import StoryPos
from raccord.world.blobstore import BlobStore
from raccord.world.store import RegistryRow, TakeRecord
from raccord.world.view import WorldSnapshot
from tests.compile.fakes import (
    FakeFrameExtractor,
    FakeFrameScorer,
    checkpoint_row,
    entity_snapshot,
    lora_row,
    make_shot,
    ref_hash,
    snapshot_for,
)
from tests.world.fakes import character_descriptor, prop_descriptor, style_descriptor

HAIR = ["#101010", "#8b4513", "#aa2200"]
CATEGORIES = ["sword", "lantern"]
WEIGHTS = [0.5, 0.8, 1.0]


@dataclasses.dataclass(frozen=True)
class Params:
    hair: str
    category: str
    weight: float
    attempt: int
    scene: int
    extra_ref: bool


def build(p: Params) -> ConditioningBundle:
    pos = StoryPos(p.scene, 2)
    refs = [(ref_hash("elena-front"), "front")]
    if p.extra_ref:
        refs.append((ref_hash("elena-full"), "full_body"))
    elena = entity_snapshot("e1", "Elena", character_descriptor(hair_color=p.hair), refs)
    sword = entity_snapshot(
        "e2", "Sword", prop_descriptor(category=p.category), [(ref_hash("sword"), "detail")]
    )
    world = snapshot_for([elena, sword], pos)
    shot = make_shot(["e1", "e2"], pos)
    defaults = load_family_defaults("wan2.x")
    return compile_bundle(
        project_id="demo",
        shot=shot,
        world=world,
        profile=defaults.capabilities,
        defaults=defaults,
        registry=(checkpoint_row(), lora_row("e1", weight=p.weight)),
        attempt=p.attempt,
    )


@settings(max_examples=30, deadline=None)
@given(
    hair=st.sampled_from(HAIR),
    category=st.sampled_from(CATEGORIES),
    weight=st.sampled_from(WEIGHTS),
    attempt=st.integers(0, 5),
    scene=st.integers(1, 5),
    extra_ref=st.booleans(),
)
def test_identical_inputs_identical_hash_and_mutations_change_it(
    hair: str, category: str, weight: float, attempt: int, scene: int, extra_ref: bool
) -> None:
    p = Params(hair, category, weight, attempt, scene, extra_ref)
    base = bundle_hash(build(p))

    # identical inputs ⇒ identical bundle_hash
    assert bundle_hash(build(p)) == base

    # mutating any single input dimension changes the hash
    mutations = [
        dataclasses.replace(p, hair=HAIR[(HAIR.index(p.hair) + 1) % len(HAIR)]),
        dataclasses.replace(
            p, category=CATEGORIES[(CATEGORIES.index(p.category) + 1) % len(CATEGORIES)]
        ),
        dataclasses.replace(p, weight=WEIGHTS[(WEIGHTS.index(p.weight) + 1) % len(WEIGHTS)]),
        dataclasses.replace(p, attempt=p.attempt + 1),
        dataclasses.replace(p, scene=p.scene + 1),
        dataclasses.replace(p, extra_ref=not p.extra_ref),
    ]
    for mutated in mutations:
        assert bundle_hash(build(mutated)) != base, mutated


def test_bundle_is_byte_identical_not_just_hash_equal() -> None:
    p = Params("#101010", "sword", 0.8, 0, 4, True)
    assert build(p).model_dump(mode="json") == build(p).model_dump(mode="json")


def test_snapshot_at_wrong_story_pos_rejected() -> None:
    pos = StoryPos(4, 2)
    elena = entity_snapshot("e1", "Elena", character_descriptor())
    world = snapshot_for([elena], StoryPos(4, 1))  # wrong resolution position
    defaults = load_family_defaults("wan2.x")
    with pytest.raises(RaccordError, match="I4"):
        compile_bundle(
            project_id="demo",
            shot=make_shot(["e1"], pos),
            world=world,
            profile=defaults.capabilities,
            defaults=defaults,
            registry=(checkpoint_row(),),
            attempt=0,
        )


def test_missing_checkpoint_rejected() -> None:
    pos = StoryPos(1, 1)
    elena = entity_snapshot("e1", "Elena", character_descriptor())
    defaults = load_family_defaults("wan2.x")
    with pytest.raises(MissingModelError, match="checkpoint"):
        compile_bundle(
            project_id="demo",
            shot=make_shot(["e1"], pos),
            world=snapshot_for([elena], pos),
            profile=defaults.capabilities,
            defaults=defaults,
            registry=(lora_row("e1"),),
            attempt=0,
        )


def test_unpinned_adapter_rejected() -> None:
    pos = StoryPos(1, 1)
    elena = entity_snapshot("e1", "Elena", character_descriptor())
    defaults = load_family_defaults("wan2.x")
    with pytest.raises(MissingModelError, match="content hash"):
        compile_bundle(
            project_id="demo",
            shot=make_shot(["e1"], pos),
            world=snapshot_for([elena], pos),
            profile=defaults.capabilities,
            defaults=defaults,
            registry=(checkpoint_row(), lora_row("e1", content_hash="")),
            attempt=0,
        )


PARENT_VIDEO = b"parent-video-bytes"


def _chained_bundle(tmp_path: Path, world: WorldSnapshot) -> ConditioningBundle:
    defaults = load_family_defaults("wan2.x")
    parent = TakeRecord(
        take_id="take-parent",
        shot_id="shot-0",
        manifest={},
        output_blob=BlobRef(content_id(PARENT_VIDEO)),
    )
    return compile_bundle(
        project_id="demo",
        shot=make_shot(["e1"], world.story_pos, parent_shot="shot-0"),
        world=world,
        profile=defaults.capabilities,
        defaults=defaults,
        registry=(checkpoint_row(),),
        attempt=0,
        blobs=BlobStore(tmp_path),
        parent_take=parent,
        parent_video=PARENT_VIDEO,
        frame_extractor=FakeFrameExtractor(),
        frame_scorer=None,
    )


def test_chain_fallback_recorded_as_unscored(tmp_path: Path) -> None:
    """Acceptance 3: no scores ⇒ last frame, 'unscored' flag in the bundle."""
    pos = StoryPos(4, 2)
    world = snapshot_for([entity_snapshot("e1", "Elena", character_descriptor())], pos)
    bundle = _chained_bundle(tmp_path, world)
    assert bundle.chain_frame is not None
    assert bundle.chain_frame.scored is False
    assert bundle.chain_frame.frame_offset_from_end == 0
    assert bundle.chain_frame.source_take_id == "take-parent"
    # the chosen frame landed in the blob store
    expected = FakeFrameExtractor().extract_last_frames(PARENT_VIDEO, 8)[-1]
    assert BlobStore(tmp_path).get(bundle.chain_frame.blob) == expected


def test_chain_rank_changes_only_the_chain_frame(tmp_path: Path) -> None:
    """M5 acceptance: same attempt, next-best rank ⇒ bundle differs ONLY in chain_frame."""
    pos = StoryPos(4, 2)
    world = snapshot_for([entity_snapshot("e1", "Elena", character_descriptor())], pos)
    defaults = load_family_defaults("wan2.x")
    parent = TakeRecord("take-parent", "shot-0", {}, BlobRef(content_id(PARENT_VIDEO)))

    def compile_at(rank: int) -> ConditioningBundle:
        return compile_bundle(
            project_id="demo",
            shot=make_shot(["e1"], pos, parent_shot="shot-0"),
            world=world,
            profile=defaults.capabilities,
            defaults=defaults,
            registry=(checkpoint_row(),),
            attempt=3,
            blobs=BlobStore(tmp_path),
            parent_take=parent,
            parent_video=PARENT_VIDEO,
            frame_extractor=FakeFrameExtractor(),
            frame_scorer=FakeFrameScorer(),
            chain_rank=rank,
        )

    rank0, rank1 = compile_at(0), compile_at(1)
    assert rank0.chain_frame != rank1.chain_frame
    assert bundle_hash(rank0) != bundle_hash(rank1)
    assert rank0.seed == rank1.seed  # same attempt: the seed must not move
    a, b = rank0.model_dump(mode="json"), rank1.model_dump(mode="json")
    assert {key for key in a if a[key] != b[key]} == {"chain_frame"}


def test_chain_rank_without_parent_rejected() -> None:
    pos = StoryPos(1, 1)
    world = snapshot_for([entity_snapshot("e1", "Elena", character_descriptor())], pos)
    defaults = load_family_defaults("wan2.x")
    with pytest.raises(RaccordError, match="no parent"):
        compile_bundle(
            project_id="demo",
            shot=make_shot(["e1"], pos),
            world=world,
            profile=defaults.capabilities,
            defaults=defaults,
            registry=(checkpoint_row(),),
            attempt=1,
            chain_rank=1,
        )


def test_chain_provenance_is_verified(tmp_path: Path) -> None:
    """parent_take / parent_video / shot.parent_shot must agree (I2/I3)."""
    pos = StoryPos(4, 2)
    world = snapshot_for([entity_snapshot("e1", "Elena", character_descriptor())], pos)
    defaults = load_family_defaults("wan2.x")
    good_take = TakeRecord("t0", "shot-0", {}, BlobRef(content_id(PARENT_VIDEO)))

    def attempt(shot_parent: str | None, take: TakeRecord | None, video: bytes) -> None:
        compile_bundle(
            project_id="demo",
            shot=make_shot(["e1"], pos, parent_shot=shot_parent),
            world=world,
            profile=defaults.capabilities,
            defaults=defaults,
            registry=(checkpoint_row(),),
            attempt=0,
            blobs=BlobStore(tmp_path),
            parent_take=take,
            parent_video=video,
            frame_extractor=FakeFrameExtractor(),
            frame_scorer=None,
        )

    with pytest.raises(RaccordError, match="belongs to shot"):
        attempt("some-other-shot", good_take, PARENT_VIDEO)  # wrong parent linkage
    with pytest.raises(RaccordError, match="no parent_shot"):
        attempt(None, good_take, PARENT_VIDEO)  # take given, no declared parent
    with pytest.raises(RaccordError, match="output blob"):
        attempt("shot-0", good_take, b"tampered-bytes")  # video != recorded blob
    with pytest.raises(RaccordError, match="requires its accepted"):
        attempt("shot-0", None, PARENT_VIDEO)  # declared parent, take missing
    attempt("shot-0", good_take, PARENT_VIDEO)  # consistent inputs compile


def test_style_entities_condition_every_shot_implicitly() -> None:
    """Blueprint: Style is project-wide; forgetting it on a shot must not
    silently drop the style block, style pins, or the style obligation."""
    pos = StoryPos(4, 2)
    elena = entity_snapshot("e1", "Elena", character_descriptor(), [(ref_hash("f"), "front")])
    noir = entity_snapshot("s1", "Noir", style_descriptor())
    world = snapshot_for([elena, noir], pos)
    shot = make_shot(["e1"], pos)  # style NOT listed on the shot
    defaults = load_family_defaults("wan2.x")
    bundle = compile_bundle(
        project_id="demo",
        shot=shot,
        world=world,
        profile=defaults.capabilities,
        defaults=defaults,
        registry=(checkpoint_row(), lora_row("s1", name="noir-style")),
        attempt=0,
    )
    assert any("visual style" in block for block in bundle.identity_blocks)
    assert any(pin.entity_id == "s1" for pin in bundle.adapters)
    contract = build_contract(shot, world, defaults)
    assert any(ob.check_id == "style" for ob in contract.obligations)


def test_bundle_hash_invariant_under_input_permutation() -> None:
    """Equivalent inputs in a different order must hash identically (I2)."""
    pos = StoryPos(4, 2)
    elena = entity_snapshot("e1", "Elena", character_descriptor(), [(ref_hash("f"), "front")])
    sword = entity_snapshot("e2", "Sword", prop_descriptor(), [(ref_hash("s"), "detail")])
    world = snapshot_for([elena, sword], pos)
    defaults = load_family_defaults("wan2.x")
    registry = (checkpoint_row(), lora_row("e1"))

    def build_with(entities: list[str], reg: tuple[RegistryRow, ...]) -> ConditioningBundle:
        return compile_bundle(
            project_id="demo",
            shot=make_shot(entities, pos),
            world=world,
            profile=defaults.capabilities,
            defaults=defaults,
            registry=reg,
            attempt=0,
        )

    forward = build_with(["e1", "e2"], registry)
    backward = build_with(["e2", "e1"], tuple(reversed(registry)))
    assert forward.identity_blocks == backward.identity_blocks
    assert forward.adapters == backward.adapters
    assert bundle_hash(forward) == bundle_hash(backward)


def test_second_checkpoint_for_family_rejected() -> None:
    """Two base checkpoints would silently race for the graph slot."""
    pos = StoryPos(1, 1)
    world = snapshot_for([entity_snapshot("e1", "Elena", character_descriptor())], pos)
    defaults = load_family_defaults("wan2.x")
    with pytest.raises(DuplicateError, match="checkpoint"):
        compile_bundle(
            project_id="demo",
            shot=make_shot(["e1"], pos),
            world=world,
            profile=defaults.capabilities,
            defaults=defaults,
            registry=(checkpoint_row("wan-a"), checkpoint_row("wan-b")),
            attempt=0,
        )


def test_chaining_without_extractor_rejected(tmp_path: Path) -> None:
    pos = StoryPos(4, 2)
    world = snapshot_for([entity_snapshot("e1", "Elena", character_descriptor())], pos)
    defaults = load_family_defaults("wan2.x")
    parent = TakeRecord("t0", "shot-0", {}, BlobRef("0" * 64))
    with pytest.raises(RaccordError, match="chaining requires"):
        compile_bundle(
            project_id="demo",
            shot=make_shot(["e1"], pos, parent_shot="shot-0"),
            world=world,
            profile=defaults.capabilities,
            defaults=defaults,
            registry=(checkpoint_row(),),
            attempt=0,
            parent_take=parent,
        )
