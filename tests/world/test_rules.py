"""M6 typed rules: content-hashed ids, story-scoped retire, scene axis."""

from pathlib import Path

import pytest
from pydantic import JsonValue

from raccord.core.errors import DuplicateError, RaccordError, RuleNotFoundError
from raccord.core.storypos import StoryPos
from raccord.world.rules import (
    AxisOfAction,
    EstablishedByFirstPass,
    LightingContinuity,
    LineBetween,
    PropCustody,
    Rule,
    StyleLock,
    parse_rule,
    rule_id_for,
    rule_params,
)
from raccord.world.store import WorldStore
from tests.world.fakes import character_descriptor, prop_descriptor


def _custody(span_from: str = "4.1", span_to: str = "4.5") -> PropCustody:
    return PropCustody(
        prop_entity="prop-1",
        holder_entity="char-1",
        span=(StoryPos.parse(span_from), StoryPos.parse(span_to)),
    )


# --- typed union -------------------------------------------------------------


def test_rule_ids_are_content_hashed_and_stable() -> None:
    a = _custody()
    b = _custody()
    assert rule_id_for(a) == rule_id_for(b)
    assert rule_id_for(a).startswith("r-")
    assert rule_id_for(a) != rule_id_for(_custody(span_to="4.6"))


def test_rules_round_trip_through_kind_and_params() -> None:
    rules: list[Rule] = [
        AxisOfAction(scene=4, anchor=LineBetween(entity_a="char-1", entity_b="char-2")),
        AxisOfAction(scene=4, anchor=EstablishedByFirstPass()),
        _custody(),
        LightingContinuity(scene=4, tolerance_profile="strict"),
        StyleLock(style_entity="style-1", scope="project"),
        StyleLock(style_entity="style-1", scope="scene", scene=4),
    ]
    for rule in rules:
        parsed = parse_rule(rule.kind, rule_params(rule))
        assert parsed == rule
        assert rule_id_for(parsed) == rule_id_for(rule)


def test_custody_condition_round_trips_and_keeps_condition_free_ids_stable() -> None:
    """M7: adding the optional condition field must not shift existing ids."""
    plain = _custody()
    conditioned = PropCustody(
        prop_entity="prop-1",
        holder_entity="char-1",
        span=(StoryPos.parse("4.1"), StoryPos.parse("4.5")),
        condition="jacket visibly torn",
    )
    # a None condition never enters the hashed params payload
    assert "condition" not in rule_params(plain)
    assert rule_params(conditioned)["condition"] == "jacket visibly torn"
    assert rule_id_for(plain) != rule_id_for(conditioned)

    parsed = parse_rule("prop_custody", rule_params(conditioned))
    assert isinstance(parsed, PropCustody)
    assert parsed.condition == "jacket visibly torn"
    reparsed_plain = parse_rule("prop_custody", rule_params(plain))
    assert isinstance(reparsed_plain, PropCustody)
    assert reparsed_plain.condition is None
    assert rule_id_for(reparsed_plain) == rule_id_for(plain)


def test_custody_span_must_be_ordered_and_single_scene() -> None:
    with pytest.raises(ValueError):
        _custody(span_from="4.5", span_to="4.1")
    with pytest.raises(ValueError):
        _custody(span_from="4.1", span_to="5.2")


def test_custody_span_contains() -> None:
    custody = _custody()
    assert not custody.contains(StoryPos.parse("3.9"))
    assert custody.contains(StoryPos.parse("4.1"))
    assert custody.contains(StoryPos.parse("4.3"))
    assert custody.contains(StoryPos.parse("4.5"))
    assert not custody.contains(StoryPos.parse("4.6"))


def test_scene_scoped_style_lock_requires_scene() -> None:
    with pytest.raises(ValueError):
        StyleLock(style_entity="style-1", scope="scene")
    with pytest.raises(ValueError):
        StyleLock(style_entity="style-1", scope="project", scene=4)


def test_parse_rule_rejects_malformed_params() -> None:
    with pytest.raises(RaccordError):
        parse_rule("prop_custody", {"label": "sword", "present": False})
    with pytest.raises(RaccordError):
        parse_rule("no_such_kind", {})


# --- store: typed add + story-scoped retire ----------------------------------


def test_add_typed_rule_uses_content_hashed_id(store: WorldStore) -> None:
    rule = _custody()
    rule_id = store.add_typed_rule(rule)
    assert rule_id == rule_id_for(rule)
    snapshot = store.world().at("4.2")
    assert [r.rule_id for r in snapshot.rules] == [rule_id]
    assert parse_rule(snapshot.rules[0].kind, snapshot.rules[0].params) == rule


def test_duplicate_typed_rule_rejected(store: WorldStore) -> None:
    store.add_typed_rule(_custody())
    with pytest.raises(DuplicateError):
        store.add_typed_rule(_custody())


def test_retire_at_story_position_bounds_the_rule(store: WorldStore) -> None:
    """Acceptance 3 (story half): before P active, at/after P gone."""
    rule_id = store.add_typed_rule(_custody())
    store.retire_rule(rule_id, story_pos="4.3")

    world = store.world()
    assert [r.rule_id for r in world.at("4.2").rules] == [rule_id]
    assert world.at("4.3").rules == ()
    assert world.at("7.1").rules == ()


def test_retire_without_position_retires_everywhere(store: WorldStore) -> None:
    rule_id = store.add_typed_rule(_custody())
    store.retire_rule(rule_id)
    world = store.world()
    for pos in ("1.1", "4.2", "9.9"):
        assert world.at(pos).rules == ()


def test_retire_is_pinned_by_world_version(store: WorldStore) -> None:
    """Acceptance 3 (wall-clock half): old versions keep the rule everywhere."""
    rule_id = store.add_typed_rule(_custody())
    version_before = store.head_version()
    store.retire_rule(rule_id, story_pos="4.3")

    world = store.world()
    old = world.at("4.4", world_version=version_before)
    assert [r.rule_id for r in old.rules] == [rule_id]
    assert world.at("4.4").rules == ()


def test_double_retire_rejected_even_with_position(store: WorldStore) -> None:
    rule_id = store.add_typed_rule(_custody())
    store.retire_rule(rule_id, story_pos="4.3")
    with pytest.raises(RuleNotFoundError):
        store.retire_rule(rule_id, story_pos="4.4")


def test_list_rules_reports_retirement(store: WorldStore) -> None:
    kept = store.add_typed_rule(_custody())
    gone = store.add_typed_rule(LightingContinuity(scene=4, tolerance_profile="strict"))
    store.retire_rule(gone, story_pos="4.3")

    rows = {row.rule_id: row for row in store.list_rules()}
    assert rows[kept].retired_at is None
    assert not rows[kept].retired
    assert rows[gone].retired
    assert rows[gone].retired_at == StoryPos.parse("4.3")
    assert rows[gone].kind == "lighting_continuity"


# --- scene axis persistence (established by first pass, frozen) ---------------


def test_scene_axis_is_write_once(store: WorldStore) -> None:
    payload: dict[str, JsonValue] = {
        "take_id": "t-91c2",
        "story_pos": "4.1",
        "subjects": {"elena": {"side": "left", "facing": "right"}},
    }
    assert store.scene_axis(4) is None
    assert store.establish_scene_axis(4, payload)
    assert store.scene_axis(4) == payload

    other = dict(payload, take_id="t-ffff")
    assert not store.establish_scene_axis(4, other)  # frozen
    assert store.scene_axis(4) == payload
    assert store.scene_axis(5) is None


def test_scene_axis_survives_reopen(tmp_project: Path) -> None:
    payload: dict[str, JsonValue] = {"take_id": "t-1", "story_pos": "4.1", "subjects": {}}
    with WorldStore(tmp_project) as first:
        first.establish_scene_axis(4, payload)
    with WorldStore(tmp_project) as second:
        assert second.scene_axis(4) == payload


def test_v4_databases_migrate_to_v5(tmp_project: Path) -> None:
    """Old projects gain the new columns without losing rule rows."""
    with WorldStore(tmp_project) as store:
        store.create_entity("Elena", character_descriptor())
        store.create_entity("Sword", prop_descriptor())
        raw = store.add_rule("custom_kind", {"note": "legacy"})
    with WorldStore(tmp_project) as reopened:
        rows = {row.rule_id: row for row in reopened.list_rules()}
        assert rows[raw].retired_at is None
