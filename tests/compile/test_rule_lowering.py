"""M6: typed rules lower into contracts (obligations + provenance) and
conditioning (custody phrases, axis/lighting hints). Acceptance 3 and 4."""

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from raccord.compile.bundle import bundle_hash, compile_bundle
from raccord.compile.contract import build_contract
from raccord.compile.defaults import load_family_defaults
from raccord.compile.models import ConditioningBundle, Obligation
from raccord.core.errors import RaccordError
from raccord.core.storypos import StoryPos
from raccord.world.rules import (
    AxisOfAction,
    EstablishedByFirstPass,
    LightingContinuity,
    LineBetween,
    PropCustody,
    Rule,
    StyleLock,
    rule_id_for,
    rule_params,
)
from raccord.world.store import WorldStore
from raccord.world.view import RuleSnapshot, WorldSnapshot
from tests.compile.fakes import checkpoint_row, entity_snapshot, make_shot, snapshot_for
from tests.world.fakes import (
    character_descriptor,
    prop_descriptor,
    style_descriptor,
)

DEFAULTS = load_family_defaults("wan2.x")


def _snapshot_rule(rule: Rule) -> RuleSnapshot:
    return RuleSnapshot(rule_id=rule_id_for(rule), kind=rule.kind, params=rule_params(rule))


def _custody(span_from: str = "4.1", span_to: str = "4.5") -> PropCustody:
    return PropCustody(
        prop_entity="e2",
        holder_entity="e1",
        span=(StoryPos.parse(span_from), StoryPos.parse(span_to)),
    )


def _world(pos: StoryPos, rules: list[Rule]) -> WorldSnapshot:
    elena = entity_snapshot("e1", "Elena", character_descriptor())
    dagger = entity_snapshot("e2", "Dagger", prop_descriptor())
    return snapshot_for([elena, dagger], pos, rules=[_snapshot_rule(rule) for rule in rules])


def _custody_obligations(world: WorldSnapshot, pos: StoryPos) -> list[Obligation]:
    contract = build_contract(make_shot(["e1"], pos), world, DEFAULTS)
    return [ob for ob in contract.obligations if ob.check_id == "prop_custody"]


# --- contract lowering: custody (acceptance 1's obligations) ------------------


def test_custody_inside_span_obliges_prop_with_holder() -> None:
    pos = StoryPos(4, 2)
    rule = _custody()
    obligations = _custody_obligations(_world(pos, [rule]), pos)
    assert len(obligations) == 1
    ob = obligations[0]
    assert ob.subject_kind == "scene"
    assert ob.params["label"] == "dagger"
    assert ob.params["holder"] == "elena"
    assert ob.params["present"] is True
    assert ob.provenance is not None
    assert ob.provenance.rule_id == rule_id_for(rule)
    assert ob.provenance.rule_type == "PropCustody"
    assert ob.threshold == DEFAULTS.thresholds["prop_custody"]


def test_custody_outside_span_in_scene_bans_the_prop() -> None:
    pos = StoryPos(4, 7)
    obligations = _custody_obligations(_world(pos, [_custody()]), pos)
    assert len(obligations) == 1
    assert obligations[0].params["present"] is False
    assert "holder" not in obligations[0].params


def test_custody_does_not_reach_other_scenes() -> None:
    pos = StoryPos(5, 1)
    assert _custody_obligations(_world(pos, [_custody()]), pos) == []


def _semantic_obligations(world: WorldSnapshot, pos: StoryPos) -> list[Obligation]:
    contract = build_contract(make_shot(["e1"], pos), world, DEFAULTS)
    return [ob for ob in contract.obligations if ob.check_id == "semantic"]


def _conditioned_custody() -> PropCustody:
    return PropCustody(
        prop_entity="e2",
        holder_entity="e1",
        span=(StoryPos.parse("4.1"), StoryPos.parse("4.5")),
        condition="blade visibly notched",
    )


def test_custody_condition_lowers_a_semantic_obligation_inside_span() -> None:
    """M7: a custody condition is a judge-only obligation while in custody."""
    pos = StoryPos(4, 2)
    rule = _conditioned_custody()
    contract = build_contract(make_shot(["e1"], pos), _world(pos, [rule]), DEFAULTS)
    semantic = [ob for ob in contract.obligations if ob.check_id == "semantic"]
    assert len(semantic) == 1
    ob = semantic[0]
    assert ob.semantic is True
    assert ob.subject_kind == "scene"
    assert ob.params["condition"] == "blade visibly notched"
    assert ob.params["label"] == "dagger"
    assert ob.provenance is not None
    assert ob.provenance.rule_id == rule_id_for(rule)
    # every structured obligation stays non-semantic
    assert all(not other.semantic for other in contract.obligations if other is not ob)


def test_custody_condition_stays_silent_outside_the_span() -> None:
    """Outside custody the ban is structural; there is nothing to judge."""
    pos = StoryPos(4, 7)
    assert _semantic_obligations(_world(pos, [_conditioned_custody()]), pos) == []


def test_custody_without_condition_lowers_no_semantic_obligation() -> None:
    pos = StoryPos(4, 2)
    assert _semantic_obligations(_world(pos, [_custody()]), pos) == []


def test_two_custody_rules_in_one_scene_do_not_collide() -> None:
    pos = StoryPos(4, 2)
    second = PropCustody(
        prop_entity="e2",
        holder_entity="e1",
        span=(StoryPos.parse("4.3"), StoryPos.parse("4.5")),
    )
    obligations = _custody_obligations(_world(pos, [_custody(), second]), pos)
    assert len(obligations) == 2
    assert len({ob.subject_id for ob in obligations}) == 2


# --- contract lowering: axis, lighting, style locks ----------------------------


def test_declared_axis_lowers_with_pair_labels() -> None:
    pos = StoryPos(4, 2)
    elena = entity_snapshot("e1", "Elena", character_descriptor())
    marcus = entity_snapshot("e3", "Marcus", character_descriptor())
    rule = AxisOfAction(scene=4, anchor=LineBetween(entity_a="e1", entity_b="e3"))
    world = snapshot_for([elena, marcus], pos, rules=[_snapshot_rule(rule)])

    contract = build_contract(make_shot(["e1", "e3"], pos), world, DEFAULTS)
    axis = [ob for ob in contract.obligations if ob.check_id == "axis_of_action"]
    assert len(axis) == 1
    assert axis[0].subject_kind == "scene"
    assert axis[0].params["mode"] == "line_between"
    assert axis[0].params["entity_a"] == "elena"
    assert axis[0].params["entity_b"] == "marcus"
    assert axis[0].provenance is not None
    assert axis[0].provenance.rule_type == "AxisOfAction"

    other = build_contract(
        make_shot(["e1", "e3"], StoryPos(5, 1)),
        snapshot_for([elena, marcus], StoryPos(5, 1), rules=[_snapshot_rule(rule)]),
        DEFAULTS,
    )
    assert [ob for ob in other.obligations if ob.check_id == "axis_of_action"] == []


def test_established_axis_lowers_with_mode_param() -> None:
    pos = StoryPos(4, 2)
    elena = entity_snapshot("e1", "Elena", character_descriptor())
    rule = AxisOfAction(scene=4, anchor=EstablishedByFirstPass())
    world = snapshot_for([elena], pos, rules=[_snapshot_rule(rule)])
    contract = build_contract(make_shot(["e1"], pos), world, DEFAULTS)
    axis = [ob for ob in contract.obligations if ob.check_id == "axis_of_action"]
    assert len(axis) == 1
    assert axis[0].params["mode"] == "established_by_first_pass"
    assert "entity_a" not in axis[0].params


def test_lighting_rule_tightens_color_thresholds_in_scene() -> None:
    pos = StoryPos(4, 2)
    elena = entity_snapshot("e1", "Elena", character_descriptor())
    rule = LightingContinuity(scene=4, tolerance_profile="strict")
    world = snapshot_for([elena], pos, rules=[_snapshot_rule(rule)])

    contract = build_contract(make_shot(["e1"], pos), world, DEFAULTS)
    color = [ob for ob in contract.obligations if ob.check_id == "color"]
    assert len(color) == 1
    assert color[0].threshold > DEFAULTS.thresholds["color"]
    assert color[0].threshold <= 1.0
    assert color[0].provenance is not None
    assert color[0].provenance.rule_type == "LightingContinuity"

    outside = build_contract(
        make_shot(["e1"], StoryPos(5, 1)),
        snapshot_for([elena], StoryPos(5, 1), rules=[_snapshot_rule(rule)]),
        DEFAULTS,
    )
    color_outside = [ob for ob in outside.obligations if ob.check_id == "color"]
    assert color_outside[0].threshold == DEFAULTS.thresholds["color"]
    assert color_outside[0].provenance is None


def test_scene_scoped_style_lock_bounds_the_obligation() -> None:
    noir = entity_snapshot("e9", "Noir", style_descriptor())
    elena = entity_snapshot("e1", "Elena", character_descriptor())
    rule = StyleLock(style_entity="e9", scope="scene", scene=4)

    inside_pos = StoryPos(4, 2)
    inside = build_contract(
        make_shot(["e1"], inside_pos),
        snapshot_for([elena, noir], inside_pos, rules=[_snapshot_rule(rule)]),
        DEFAULTS,
    )
    style_in = [ob for ob in inside.obligations if ob.check_id == "style"]
    assert len(style_in) == 1
    assert style_in[0].provenance is not None
    assert style_in[0].provenance.rule_type == "StyleLock"

    outside_pos = StoryPos(5, 1)
    outside = build_contract(
        make_shot(["e1"], outside_pos),
        snapshot_for([elena, noir], outside_pos, rules=[_snapshot_rule(rule)]),
        DEFAULTS,
    )
    assert [ob for ob in outside.obligations if ob.check_id == "style"] == []


def test_unlocked_style_entity_keeps_project_wide_obligation() -> None:
    noir = entity_snapshot("e9", "Noir", style_descriptor())
    pos = StoryPos(5, 1)
    contract = build_contract(make_shot([], pos), snapshot_for([noir], pos), DEFAULTS)
    style = [ob for ob in contract.obligations if ob.check_id == "style"]
    assert len(style) == 1
    assert style[0].provenance is None


def test_malformed_known_kind_rule_fails_loudly() -> None:
    pos = StoryPos(4, 2)
    elena = entity_snapshot("e1", "Elena", character_descriptor())
    bad = RuleSnapshot(rule_id="r1", kind="prop_custody", params={"label": "sword"})
    world = snapshot_for([elena], pos, rules=[bad])
    with pytest.raises(RaccordError):
        build_contract(make_shot(["e1"], pos), world, DEFAULTS)


def test_unknown_rule_kind_keeps_legacy_lowering() -> None:
    pos = StoryPos(4, 2)
    elena = entity_snapshot("e1", "Elena", character_descriptor())
    rule = RuleSnapshot(rule_id="r1", kind="custom_kind", params={"note": "x"})
    world = snapshot_for([elena], pos, rules=[rule])
    contract = build_contract(make_shot(["e1"], pos), world, DEFAULTS)
    custom = [ob for ob in contract.obligations if ob.check_id == "custom_kind"]
    assert len(custom) == 1
    assert custom[0].params == {"note": "x"}
    assert custom[0].provenance is None


def test_render_text_shows_provenance() -> None:
    pos = StoryPos(4, 2)
    rule = _custody()
    contract = build_contract(make_shot(["e1"], pos), _world(pos, [rule]), DEFAULTS)
    text = contract.render_text()
    assert f"from PropCustody {rule_id_for(rule)}" in text


# --- acceptance 3: retire at P, contracts pin the world version ---------------


def test_retire_at_position_splits_obligations(store: WorldStore) -> None:
    elena = store.create_entity("Elena", character_descriptor())
    dagger = store.create_entity("Dagger", prop_descriptor())
    rule = PropCustody(
        prop_entity=dagger,
        holder_entity=elena,
        span=(StoryPos.parse("4.1"), StoryPos.parse("4.5")),
    )
    rule_id = store.add_typed_rule(rule)
    version = store.head_version()

    def custody_count(shot_pos: StoryPos) -> int:
        contract = build_contract(
            make_shot([elena], shot_pos), store.world().at(shot_pos), DEFAULTS
        )
        return sum(ob.check_id == "prop_custody" for ob in contract.obligations)

    assert custody_count(StoryPos(4, 2)) == 1
    assert custody_count(StoryPos(4, 4)) == 1

    store.retire_rule(rule_id, story_pos="4.4")
    assert custody_count(StoryPos(4, 2)) == 1  # before P: kept
    assert custody_count(StoryPos(4, 4)) == 0  # at/after P: gone

    # two clocks: the pinned old version still sees the rule at 4.4
    pinned = store.world().at(StoryPos(4, 4), world_version=version)
    contract = build_contract(make_shot([elena], StoryPos(4, 4)), pinned, DEFAULTS)
    assert sum(ob.check_id == "prop_custody" for ob in contract.obligations) == 1
    assert any(
        ob.provenance is not None and ob.provenance.rule_id == rule_id
        for ob in contract.obligations
    )


# --- conditioning lowering (acceptance 4) --------------------------------------


def _compile(pos: StoryPos, rules: list[Rule]) -> ConditioningBundle:
    return compile_bundle(
        project_id="proj-1",
        shot=make_shot(["e1"], pos),
        world=_world(pos, rules),
        profile=DEFAULTS.capabilities,
        defaults=DEFAULTS,
        registry=[checkpoint_row()],
        attempt=1,
    )


def test_custody_adds_holding_phrase_to_holder_only_inside_span() -> None:
    inside = _compile(StoryPos(4, 2), [_custody()])
    holder_blocks = [block for block in inside.identity_blocks if block.startswith("Elena")]
    assert len(holder_blocks) == 1
    assert "holding dagger" in holder_blocks[0]

    outside = _compile(StoryPos(4, 7), [_custody()])
    assert all("holding" not in block for block in outside.identity_blocks)

    bare = _compile(StoryPos(4, 2), [])
    assert all("holding" not in block for block in bare.identity_blocks)


def test_axis_and_lighting_add_hints_to_motion_block() -> None:
    axis = AxisOfAction(scene=4, anchor=LineBetween(entity_a="e1", entity_b="e2"))
    lighting = LightingContinuity(scene=4, tolerance_profile="strict")
    bundle = _compile(StoryPos(4, 2), [axis, lighting])
    assert "axis: hold line elena-dagger" in bundle.motion_block
    assert "lighting: continuous (strict)" in bundle.motion_block

    outside = _compile(StoryPos(5, 1), [axis, lighting])
    assert "axis" not in outside.motion_block
    assert "lighting" not in outside.motion_block


@settings(max_examples=30, deadline=None)
@given(
    shot_no=st.integers(0, 9),
    span_from=st.integers(0, 9),
    span_width=st.integers(0, 9),
)
def test_custody_conditioning_is_span_gated_and_deterministic(
    shot_no: int, span_from: int, span_width: int
) -> None:
    """Acceptance 4 property: the phrase appears iff the shot sits in the
    span, and the bundle hash moves accordingly (and only then)."""
    pos = StoryPos(4, shot_no)
    custody = PropCustody(
        prop_entity="e2",
        holder_entity="e1",
        span=(StoryPos(4, span_from), StoryPos(4, span_from + span_width)),
    )
    with_rule = _compile(pos, [custody])
    without_rule = _compile(pos, [])
    again = _compile(pos, [custody])

    assert bundle_hash(with_rule) == bundle_hash(again)  # I2: deterministic
    in_span = custody.contains(pos)
    holder_block = next(b for b in with_rule.identity_blocks if b.startswith("Elena"))
    assert ("holding dagger" in holder_block) == in_span
    if in_span:
        assert bundle_hash(with_rule) != bundle_hash(without_rule)
    else:
        assert bundle_hash(with_rule) == bundle_hash(without_rule)
