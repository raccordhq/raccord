"""Pass 2: identity blocks are deterministic compiler artifacts (I6)."""

import dataclasses

import pytest

from raccord.compile.identity import build_identity_block
from raccord.core.errors import RaccordError, UnknownModelFamilyError
from raccord.world.descriptors import Descriptor
from tests.compile.fakes import entity_snapshot, resolved
from tests.world.fakes import (
    character_descriptor,
    location_descriptor,
    prop_descriptor,
    style_descriptor,
)

ELENA = resolved(entity_snapshot("e1", "Elena", character_descriptor(hair_color="#8b4513")))


def test_rendering_is_deterministic() -> None:
    assert build_identity_block(ELENA, "wan2.x") == build_identity_block(ELENA, "wan2.x")


def test_character_attributes_in_declaration_order() -> None:
    block = build_identity_block(ELENA, "wan2.x")
    values = ["#8b4513", "long", "wavy", "green", "slim", "30s", "olive", "scar"]
    positions = [block.index(v) for v in values]
    assert positions == sorted(positions), block


def test_block_names_entity_and_state() -> None:
    block = build_identity_block(ELENA, "wan2.x")
    assert "Elena" in block
    assert "default" in block


def test_all_kinds_render() -> None:
    descriptors: list[Descriptor] = [
        prop_descriptor(),
        location_descriptor(),
        style_descriptor(),
    ]
    for i, descriptor in enumerate(descriptors):
        block = build_identity_block(
            resolved(entity_snapshot(f"e{i}", f"thing-{i}", descriptor)), "wan2.x"
        )
        assert block


def test_style_block_carries_style_vocabulary() -> None:
    block = build_identity_block(
        resolved(entity_snapshot("s1", "Noir", style_descriptor())), "wan2.x"
    )
    assert "visual style" in block
    assert "35mm film" in block


def test_unknown_family_raises() -> None:
    with pytest.raises(UnknownModelFamilyError):
        build_identity_block(ELENA, "no-such-family")


def test_unrenderable_kind_raises() -> None:
    broken = dataclasses.replace(ELENA.entity, kind="wardrobe")
    with pytest.raises(RaccordError, match="wardrobe"):
        build_identity_block(dataclasses.replace(ELENA, entity=broken), "wan2.x")
