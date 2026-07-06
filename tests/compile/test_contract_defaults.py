"""Acceptance 5: continuity contracts; family defaults data file."""

import pytest

from raccord.compile.contract import build_contract
from raccord.compile.defaults import load_family_defaults
from raccord.core.errors import UnknownModelFamilyError
from raccord.core.storypos import StoryPos
from raccord.world.rules import PropCustody, rule_id_for, rule_params
from raccord.world.view import RuleSnapshot
from tests.compile.fakes import entity_snapshot, make_shot, snapshot_for
from tests.world.fakes import (
    character_descriptor,
    location_descriptor,
    prop_descriptor,
    style_descriptor,
)


def test_contract_covers_every_entity_state() -> None:
    pos = StoryPos(4, 2)
    elena = entity_snapshot("e1", "Elena", character_descriptor())
    sword = entity_snapshot("e2", "Sword", prop_descriptor())
    noir = entity_snapshot("e3", "Noir", style_descriptor())
    rule = RuleSnapshot(
        rule_id="r1",
        kind="axis_of_action",
        params={"scene": 4, "anchor": {"mode": "established_by_first_pass"}},
    )
    world = snapshot_for([elena, sword, noir], pos, rules=[rule])
    defaults = load_family_defaults("wan2.x")

    contract = build_contract(make_shot(["e1", "e2", "e3"], pos), world, defaults)

    by_subject = {(ob.check_id, ob.subject_id) for ob in contract.obligations}
    for entity in (elena, sword):
        subject = f"{entity.entity_id}/{entity.active_state_id}"
        assert ("identity", subject) in by_subject
        assert ("color", subject) in by_subject
    assert ("style", f"e3/{noir.active_state_id}") in by_subject
    assert ("axis_of_action", "4:r1") in by_subject


def test_contract_emits_appearance_for_characters_and_props() -> None:
    """M5: character and prop states owe an appearance obligation; locations don't."""
    pos = StoryPos(4, 2)
    elena = entity_snapshot("e1", "Elena", character_descriptor())
    sword = entity_snapshot("e2", "Sword", prop_descriptor())
    alley = entity_snapshot("e3", "Alley", location_descriptor())
    world = snapshot_for([elena, sword, alley], pos)
    defaults = load_family_defaults("wan2.x")

    contract = build_contract(make_shot(["e1", "e2", "e3"], pos), world, defaults)

    by_subject = {(ob.check_id, ob.subject_id) for ob in contract.obligations}
    assert ("appearance", f"e1/{elena.active_state_id}") in by_subject
    assert ("appearance", f"e2/{sword.active_state_id}") in by_subject
    assert ("appearance", f"e3/{alley.active_state_id}") not in by_subject
    thresholds = {ob.check_id: ob.threshold for ob in contract.obligations}
    assert thresholds["appearance"] == defaults.thresholds["appearance"]


def test_contract_emits_prop_presence_for_props_only() -> None:
    """M5: prop states owe a presence obligation carrying the detection label."""
    pos = StoryPos(4, 2)
    elena = entity_snapshot("e1", "Elena", character_descriptor())
    sword = entity_snapshot("e2", "Sword", prop_descriptor())
    world = snapshot_for([elena, sword], pos)
    defaults = load_family_defaults("wan2.x")

    contract = build_contract(make_shot(["e1", "e2"], pos), world, defaults)

    by_key = {(ob.check_id, ob.subject_id): ob for ob in contract.obligations}
    subject = f"e2/{sword.active_state_id}"
    assert ("prop_presence", subject) in by_key
    assert ("prop_presence", f"e1/{elena.active_state_id}") not in by_key
    presence = by_key[("prop_presence", subject)]
    assert presence.subject_kind == "entity_state"
    assert presence.params["label"] == "sword"
    assert presence.threshold == defaults.thresholds["prop_presence"]
    appearance = by_key[("appearance", subject)]
    assert appearance.params["label"] == "sword"


def test_custody_rule_flows_to_scene_obligation() -> None:
    """M6: typed prop_custody rules lower to scene obligations with the rule id."""
    pos = StoryPos(4, 2)
    elena = entity_snapshot("e1", "Elena", character_descriptor())
    sword = entity_snapshot("e2", "Sword", prop_descriptor())
    rule = PropCustody(
        prop_entity="e2",
        holder_entity="e1",
        span=(StoryPos(4, 1), StoryPos(4, 5)),
    )
    snapshot = RuleSnapshot(rule_id=rule_id_for(rule), kind=rule.kind, params=rule_params(rule))
    world = snapshot_for([elena, sword], pos, rules=[snapshot])
    defaults = load_family_defaults("wan2.x")

    contract = build_contract(make_shot(["e1", "e2"], pos), world, defaults)

    custody = [ob for ob in contract.obligations if ob.check_id == "prop_custody"]
    assert len(custody) == 1
    assert custody[0].subject_kind == "scene"
    assert custody[0].subject_id == f"4:{rule_id_for(rule)}"
    assert custody[0].params == {"label": "sword", "holder": "elena", "present": True}
    assert custody[0].threshold == defaults.thresholds["prop_custody"]
    assert custody[0].provenance is not None
    assert custody[0].provenance.rule_id == rule_id_for(rule)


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
