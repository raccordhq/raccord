"""Human-readable world text shared by the CLI and the UI (M9).

Rule descriptions and the continuity timeline (state switches, rule spans,
retirements) — pure reads over the store, entity ids resolved to names.
"""

import json

from raccord.core.storypos import StoryPos
from raccord.world.events import RuleAdded, RuleRetired, StateSwitchedAt
from raccord.world.rules import (
    RULE_KINDS,
    AxisOfAction,
    LightingContinuity,
    LineBetween,
    PropCustody,
    StyleLock,
    parse_rule,
)
from raccord.world.store import RuleRow, WorldStore

TimelineEntry = tuple[StoryPos, int, str]
"""One timeline row: (story position, event-log order for ties, text)."""


def entity_names(store: WorldStore) -> dict[str, str]:
    """Entity id → display name, for resolving rule references."""
    return {e.entity_id: e.name for e in store.world().at("0.0").entities}


def describe_rule(row: RuleRow, names: dict[str, str]) -> str:
    """One-line human description of a stored rule."""
    if row.kind not in RULE_KINDS:
        return f"{row.kind} {json.dumps(row.params, sort_keys=True)}"
    rule = parse_rule(row.kind, row.params)
    if isinstance(rule, PropCustody):
        prop = names.get(rule.prop_entity, rule.prop_entity)
        holder = names.get(rule.holder_entity, rule.holder_entity)
        return f"PropCustody: {prop} with {holder} {rule.span[0]}–{rule.span[1]}"
    if isinstance(rule, AxisOfAction):
        if isinstance(rule.anchor, LineBetween):
            pair = (
                f"{names.get(rule.anchor.entity_a, rule.anchor.entity_a)}"
                f"-{names.get(rule.anchor.entity_b, rule.anchor.entity_b)}"
            )
            anchor = f"line {pair}"
        else:
            anchor = "established by first pass"
        return f"AxisOfAction: scene {rule.scene}, {anchor}"
    if isinstance(rule, LightingContinuity):
        return f"LightingContinuity: scene {rule.scene}, {rule.tolerance_profile}"
    style_name = names.get(rule.style_entity, rule.style_entity)
    where = "project-wide" if rule.scope == "project" else f"scene {rule.scene}"
    return f"StyleLock: {style_name}, {where}"


def timeline_entries(store: WorldStore) -> list[TimelineEntry]:
    """The continuity timeline: state switches, rule spans, retirements.

    Unsorted; callers sort by ``(story_pos, order)`` for the two-clock
    deterministic ordering.
    """
    names = entity_names(store)
    snapshot = store.world().at("0.0")
    state_names = {s.state_id: s.name for e in snapshot.entities for s in e.states}
    entries: list[TimelineEntry] = []
    for order, event in enumerate(store.events()):
        if isinstance(event, StateSwitchedAt):
            entity = names.get(event.entity_id, event.entity_id)
            state = state_names.get(event.state_id, event.state_id)
            entries.append((event.story_pos, order, f"{entity} -> {state} (state switch)"))
        elif isinstance(event, RuleAdded) and event.kind in RULE_KINDS:
            rule = parse_rule(event.kind, dict(event.params))
            if isinstance(rule, PropCustody):
                prop = names.get(rule.prop_entity, rule.prop_entity)
                holder = names.get(rule.holder_entity, rule.holder_entity)
                text = (
                    f"{rule.span[0]}–{rule.span[1]}  PropCustody {event.rule_id}: "
                    f"{prop} with {holder}"
                )
                entries.append((rule.span[0], order, text))
            elif isinstance(rule, AxisOfAction):
                if isinstance(rule.anchor, LineBetween):
                    pair = (
                        f"{names.get(rule.anchor.entity_a, rule.anchor.entity_a)}"
                        f"-{names.get(rule.anchor.entity_b, rule.anchor.entity_b)}"
                    )
                    anchor = f"line {pair}"
                else:
                    anchor = "established by first pass"
                entries.append(
                    (StoryPos(rule.scene, 0), order, f"AxisOfAction {event.rule_id}: {anchor}")
                )
            elif isinstance(rule, LightingContinuity):
                entries.append(
                    (
                        StoryPos(rule.scene, 0),
                        order,
                        f"LightingContinuity {event.rule_id}: {rule.tolerance_profile}",
                    )
                )
            elif isinstance(rule, StyleLock):
                pos = StoryPos(rule.scene, 0) if rule.scene is not None else StoryPos(0, 0)
                style_name = names.get(rule.style_entity, rule.style_entity)
                where = "project-wide" if rule.scope == "project" else f"scene {rule.scene}"
                entries.append((pos, order, f"StyleLock {event.rule_id}: {style_name}, {where}"))
        elif isinstance(event, RuleRetired):
            pos = event.story_pos if event.story_pos is not None else StoryPos(0, 0)
            suffix = "" if event.story_pos is not None else " (everywhere)"
            entries.append((pos, order, f"rule {event.rule_id} retired{suffix}"))
    return entries
