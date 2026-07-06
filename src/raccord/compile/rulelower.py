"""Rule lowering (M6): typed world rules feed BOTH compiler directions.

Rules are declarative constraints (blueprint): each active rule lowers into
contract obligations (what the linter verifies) and into conditioning hints
(what the generator is nudged toward). This module holds the shared
machinery: parsing active rules out of a snapshot, resolving entity labels,
custody phrases, and the canonical hint wording (I6 — all rule-derived text
is compiler-owned).
"""

from collections.abc import Sequence
from dataclasses import dataclass

from raccord.core.errors import EntityNotFoundError
from raccord.core.storypos import StoryPos
from raccord.world.descriptors import PropDescriptor
from raccord.world.rules import (
    RULE_KINDS,
    AxisOfAction,
    LightingContinuity,
    LineBetween,
    PropCustody,
    Rule,
    StyleLock,
    ToleranceProfile,
    parse_rule,
)
from raccord.world.view import RuleSnapshot, WorldSnapshot

TOLERANCE_TIGHTEN: dict[ToleranceProfile, float] = {"strict": 0.10, "normal": 0.05, "loose": 0.02}
"""How much a LightingContinuity profile raises the scene's color threshold."""


@dataclass(frozen=True, slots=True)
class ActiveRule:
    """A typed rule paired with its id, active at the resolved position."""

    rule_id: str
    rule: Rule


def split_rules(
    rules: Sequence[RuleSnapshot],
) -> tuple[tuple[ActiveRule, ...], tuple[RuleSnapshot, ...]]:
    """Partition snapshot rules into typed rules and unknown-kind leftovers.

    Order is preserved (snapshots arrive sorted by rule id, keeping every
    downstream lowering deterministic).

    Raises:
        RaccordError: If a known-kind rule carries malformed params — a
            half-understood rule must never lower approximately.
    """
    typed: list[ActiveRule] = []
    generic: list[RuleSnapshot] = []
    for snapshot in rules:
        if snapshot.kind in RULE_KINDS:
            rule = parse_rule(snapshot.kind, snapshot.params)
            typed.append(ActiveRule(rule_id=snapshot.rule_id, rule=rule))
        else:
            generic.append(snapshot)
    return tuple(typed), tuple(generic)


def entity_label(world: WorldSnapshot, entity_id: str) -> str:
    """The detection/conditioning label of an entity: its name, lowercased.

    The same convention the M5 contract uses for appearance/presence
    obligations, so rules and entity obligations query detectors alike.

    Raises:
        EntityNotFoundError: If the rule references an unknown entity.
    """
    for entity in world.entities:
        if entity.entity_id == entity_id:
            return entity.name.lower()
    raise EntityNotFoundError(entity_id)


def custody_phrase(world: WorldSnapshot, custody: PropCustody) -> str:
    """Canonical "holding ..." wording for the holder's identity block (I6)."""
    label = entity_label(world, custody.prop_entity)
    for entity in world.entities:
        if entity.entity_id == custody.prop_entity and isinstance(
            entity.descriptor, PropDescriptor
        ):
            return f"holding {label} ({entity.descriptor.category}, {entity.descriptor.color_hex})"
    return f"holding {label}"


def carrying_phrases(
    world: WorldSnapshot, active: Sequence[ActiveRule], pos: StoryPos
) -> dict[str, tuple[str, ...]]:
    """Per-holder custody phrases for shots inside a span, by entity id.

    Deterministic: phrases sort by rule id per holder (I2).
    """
    by_holder: dict[str, list[tuple[str, str]]] = {}
    for item in active:
        if isinstance(item.rule, PropCustody) and item.rule.contains(pos):
            by_holder.setdefault(item.rule.holder_entity, []).append(
                (item.rule_id, custody_phrase(world, item.rule))
            )
    return {
        holder: tuple(phrase for _, phrase in sorted(pairs)) for holder, pairs in by_holder.items()
    }


def scene_hints(world: WorldSnapshot, active: Sequence[ActiveRule], scene: int) -> tuple[str, ...]:
    """Canonical axis/lighting hint tokens for the shot's scene (I6).

    Appended to the motion block by bundle assembly; deterministic order
    (rules arrive sorted by rule id).
    """
    hints: list[str] = []
    for item in active:
        rule = item.rule
        if isinstance(rule, AxisOfAction) and rule.scene == scene:
            if isinstance(rule.anchor, LineBetween):
                pair = (
                    f"{entity_label(world, rule.anchor.entity_a)}"
                    f"-{entity_label(world, rule.anchor.entity_b)}"
                )
                hints.append(f"axis: hold line {pair}")
            else:
                hints.append("axis: hold established line")
        elif isinstance(rule, LightingContinuity) and rule.scene == scene:
            hints.append(f"lighting: continuous ({rule.tolerance_profile})")
    return tuple(hints)


def lighting_adjustment(
    active: Sequence[ActiveRule], scene: int
) -> tuple[float, ActiveRule | None]:
    """The color-threshold tightening for a scene: (delta, driving rule).

    With several lighting rules on one scene the strictest wins; ties go to
    the smallest rule id (deterministic).
    """
    best: tuple[float, ActiveRule] | None = None
    for item in active:
        rule = item.rule
        if isinstance(rule, LightingContinuity) and rule.scene == scene:
            delta = TOLERANCE_TIGHTEN[rule.tolerance_profile]
            wins = best is None or delta > best[0]
            if wins or (best is not None and delta == best[0] and item.rule_id < best[1].rule_id):
                best = (delta, item)
    if best is None:
        return 0.0, None
    return best


def style_lock_for(
    active: Sequence[ActiveRule], style_entity_id: str, scene: int
) -> tuple[bool, ActiveRule | None]:
    """Whether a locked style entity is in scope here: (locked, covering rule).

    ``locked`` is True when ANY StyleLock names the entity; the covering
    rule is the first (by rule id) whose scope contains the scene, or
    ``None`` when the entity is locked but out of scope.
    """
    locked = False
    covering: ActiveRule | None = None
    for item in active:
        rule = item.rule
        if not isinstance(rule, StyleLock) or rule.style_entity != style_entity_id:
            continue
        locked = True
        in_scope = rule.scope == "project" or rule.scene == scene
        if in_scope and covering is None:
            covering = item
    return locked, covering
