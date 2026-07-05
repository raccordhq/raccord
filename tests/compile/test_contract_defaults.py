"""Acceptance 5: continuity contracts; family defaults data file."""

import pytest

from raccord.compile.contract import build_contract
from raccord.compile.defaults import load_family_defaults
from raccord.core.errors import UnknownModelFamilyError
from raccord.core.storypos import StoryPos
from raccord.world.view import RuleSnapshot
from tests.compile.fakes import entity_snapshot, make_shot, snapshot_for
from tests.world.fakes import character_descriptor, prop_descriptor, style_descriptor


def test_contract_covers_every_entity_state() -> None:
    pos = StoryPos(4, 2)
    elena = entity_snapshot("e1", "Elena", character_descriptor())
    sword = entity_snapshot("e2", "Sword", prop_descriptor())
    noir = entity_snapshot("e3", "Noir", style_descriptor())
    rule = RuleSnapshot(rule_id="r1", kind="axis_of_action", params={"scene": 4})
    world = snapshot_for([elena, sword, noir], pos, rules=[rule])
    defaults = load_family_defaults("wan2.x")

    contract = build_contract(make_shot(["e1", "e2", "e3"], pos), world, defaults)

    by_subject = {(ob.check_id, ob.subject_id) for ob in contract.obligations}
    for entity in (elena, sword):
        subject = f"{entity.entity_id}/{entity.active_state_id}"
        assert ("identity", subject) in by_subject
        assert ("color", subject) in by_subject
    assert ("style", f"e3/{noir.active_state_id}") in by_subject
    assert ("axis_of_action", "4") in by_subject


def test_thresholds_come_from_family_defaults() -> None:
    pos = StoryPos(1, 1)
    elena = entity_snapshot("e1", "Elena", character_descriptor())
    defaults = load_family_defaults("wan2.x")
    contract = build_contract(make_shot(["e1"], pos), snapshot_for([elena], pos), defaults)
    thresholds = {ob.check_id: ob.threshold for ob in contract.obligations}
    assert thresholds["identity"] == defaults.thresholds["identity"]
    assert thresholds["color"] == defaults.thresholds["color"]


def test_contract_renders_readable_text() -> None:
    pos = StoryPos(4, 2)
    elena = entity_snapshot("e1", "Elena", character_descriptor())
    defaults = load_family_defaults("wan2.x")
    contract = build_contract(make_shot(["e1"], pos), snapshot_for([elena], pos), defaults)
    text = contract.render_text()
    assert "shot-1" in text
    assert "4.2" in text
    assert "[identity]" in text
    assert "[color]" in text
    assert "Elena" in text


def test_wan_defaults_load_and_are_sane() -> None:
    defaults = load_family_defaults("wan2.x")
    assert defaults.family == "wan2.x"
    assert defaults.capabilities.reference_budget >= 1
    assert defaults.capabilities.supports_i2v
    assert defaults.sampler.steps > 0
    assert defaults.negative_block
    assert {"identity", "color"} <= set(defaults.thresholds)
    assert load_family_defaults("wan2.x") is defaults  # cached


def test_unknown_family_rejected() -> None:
    with pytest.raises(UnknownModelFamilyError):
        load_family_defaults("no-such-family")
    with pytest.raises(UnknownModelFamilyError):
        load_family_defaults("../escape")
