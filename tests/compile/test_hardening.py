"""Ladder step 2 (M4): fault-directed hardening of a bundle's conditioning."""

from raccord.compile.bundle import bundle_hash, compile_bundle
from raccord.compile.defaults import load_family_defaults
from raccord.compile.identity import build_identity_block
from raccord.compile.models import ConditioningBundle, Hardening
from raccord.compile.references import select_references
from raccord.core.storypos import StoryPos
from tests.compile.fakes import (
    checkpoint_row,
    entity_snapshot,
    make_shot,
    ref_hash,
    resolved,
    snapshot_for,
)
from tests.world.fakes import character_descriptor

ELENA = resolved(entity_snapshot("e1", "Elena", character_descriptor(hair_color="#8b4513")))

LEGACY_BLOCK = (
    "Elena (default): character; hair #8b4513, long, wavy; eyes green; "
    "build slim; age 30s; skin olive; marks: scar over left eyebrow"
)


def test_unhardened_rendering_is_byte_identical_to_m2() -> None:
    """The segment rework must not change any existing bundle (I2)."""
    assert build_identity_block(ELENA, "wan2.x") == LEGACY_BLOCK


def test_promoted_attribute_moves_first_and_keeps_the_rest_in_order() -> None:
    block = build_identity_block(ELENA, "wan2.x", promote="marks")
    assert block.startswith("Elena (default): character; marks: scar over left eyebrow; hair")
    # the same segments, just reordered
    prefix = "Elena (default): character; "
    legacy_segments = LEGACY_BLOCK.removeprefix(prefix).split("; ")
    hardened_segments = block.removeprefix(prefix).split("; ")
    assert sorted(hardened_segments) == sorted(legacy_segments)
    # everything after the promoted segment keeps declaration order
    assert hardened_segments[1:] == [s for s in legacy_segments if not s.startswith("marks")]


def test_unknown_promotion_is_a_no_op() -> None:
    assert build_identity_block(ELENA, "wan2.x", promote="nonexistent") == LEGACY_BLOCK
    assert build_identity_block(ELENA, "wan2.x", promote=None) == LEGACY_BLOCK


def test_hardened_reference_selection_prefers_detail_for_the_subject() -> None:
    elena = resolved(
        entity_snapshot(
            "e1",
            "Elena",
            character_descriptor(),
            refs=[(ref_hash("elena-front"), "front"), (ref_hash("elena-detail"), "detail")],
        )
    )
    marco = resolved(
        entity_snapshot(
            "e2",
            "Marco",
            character_descriptor(),
            refs=[(ref_hash("marco-front"), "front")],
        )
    )
    profile = load_family_defaults("wan2.x").capabilities.model_copy(update={"reference_budget": 2})
    plain = select_references([elena, marco], "close", profile)
    hardening = Hardening(entity_id="e1", state_id="e1-s0", attribute="marks")
    hardened = select_references([elena, marco], "close", profile, hardening=hardening)
    assert hardened != plain
    assert hardened[0].sha256 == ref_hash("elena-detail")
    # the other entity's ranking is untouched by someone else's hardening
    assert ref_hash("marco-front") not in {r.sha256 for r in hardened[:1]}


def test_hardened_bundle_differs_only_in_blocks_and_references() -> None:
    elena = entity_snapshot(
        "e1",
        "Elena",
        character_descriptor(),
        refs=[(ref_hash("elena-front"), "front"), (ref_hash("elena-detail"), "detail")],
    )
    pos = StoryPos(1, 1)
    world = snapshot_for([elena], pos)
    shot = make_shot(["e1"], pos, framing="close")
    defaults = load_family_defaults("wan2.x")
    profile = defaults.capabilities.model_copy(update={"reference_budget": 1})

    def compile_with(hardening: Hardening | None) -> ConditioningBundle:
        return compile_bundle(
            project_id="proj",
            shot=shot,
            world=world,
            profile=profile,
            defaults=defaults,
            registry=[checkpoint_row()],
            attempt=2,
            hardening=hardening,
        )

    plain = compile_with(None)
    hardened = compile_with(Hardening(entity_id="e1", state_id="e1-s0", attribute="marks"))
    assert bundle_hash(plain) != bundle_hash(hardened)
    assert hardened.identity_blocks != plain.identity_blocks
    assert hardened.references != plain.references
    # nothing else moves: same seed, sampler, adapters, negative block
    assert hardened.seed == plain.seed
    assert hardened.sampler_params == plain.sampler_params
    assert hardened.adapters == plain.adapters
    assert hardened.negative_block == plain.negative_block
    assert hardened.motion_block == plain.motion_block
