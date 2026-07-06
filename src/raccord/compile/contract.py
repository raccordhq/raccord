"""Continuity contracts: per-shot verifiable obligations, compiled not authored."""

from collections.abc import Mapping, Sequence

from pydantic import JsonValue

from raccord.compile.models import ContinuityContract, FamilyDefaults, Obligation, RuleProvenance
from raccord.compile.passes import resolve_entities
from raccord.compile.rulelower import (
    ActiveRule,
    entity_label,
    lighting_adjustment,
    split_rules,
    style_lock_for,
)
from raccord.world.rules import AxisOfAction, LineBetween, PropCustody
from raccord.world.shots import Shot
from raccord.world.view import RuleSnapshot, WorldSnapshot

_DEFAULT_THRESHOLD = 0.5


def _provenance(item: ActiveRule) -> RuleProvenance:
    return RuleProvenance(rule_id=item.rule_id, rule_type=type(item.rule).__name__)


def build_contract(
    shot: Shot,
    world: WorldSnapshot,
    defaults: FamilyDefaults,
    rules: Sequence[RuleSnapshot] | None = None,
    thresholds: Mapping[str, float] | None = None,
) -> ContinuityContract:
    """Compile the shot's obligations from entities on screen plus rules.

    Every non-style entity state owes identity and color obligations;
    characters and props additionally owe an appearance obligation, props a
    presence obligation (M5) and locations a geometry (gross-layout)
    obligation (M6) — the label-carrying ones name the detector query.
    Style entities owe a style lock: project-wide by default, bounded by an
    active StyleLock rule's scope when one names them (M6).

    Typed world rules lower with provenance (M6): PropCustody emits a scene
    obligation (prop-with-holder inside the span, prop-banned outside it),
    AxisOfAction emits an axis obligation for its scene, LightingContinuity
    tightens the scene's color thresholds. Unknown rule kinds keep the M3
    generic scene-obligation lowering.

    Args:
        shot: The shot intent.
        world: Snapshot resolved at the shot's story position (I4).
        defaults: Family defaults carrying per-check thresholds.
        rules: Rule overrides; defaults to the snapshot's active rules.
        thresholds: Calibrated per-check thresholds (M5); ``None`` falls
            back to the family defaults. Whatever mapping is used here is
            snapshot into the contract's obligations, so verdicts judged
            against it stay interpretable after calibration moves on.

    Raises:
        RaccordError: If a known-kind rule carries malformed params.
        EntityNotFoundError: If a rule references an unknown entity.
    """
    resolved = resolve_entities(shot, world)
    active_rules = world.rules if rules is None else tuple(rules)
    effective = defaults.thresholds if thresholds is None else thresholds
    typed, generic = split_rules(active_rules)
    scene = shot.story_pos.scene
    color_delta, color_rule = lighting_adjustment(typed, scene)

    obligations: list[Obligation] = []
    for item in resolved:
        subject = f"{item.entity.entity_id}/{item.state.state_id}"
        params: dict[str, JsonValue] = {
            "entity": item.entity.name,
            "state": item.state.name,
        }
        if item.entity.kind == "style":
            locked, covering = style_lock_for(typed, item.entity.entity_id, scene)
            if locked and covering is None:
                continue  # locked but out of scope: no obligation here
            obligations.append(
                Obligation(
                    check_id="style",
                    subject_kind="style",
                    subject_id=subject,
                    params=params,
                    threshold=effective.get("style", _DEFAULT_THRESHOLD),
                    provenance=_provenance(covering) if covering is not None else None,
                )
            )
            continue
        check_ids = ["identity", "color"]
        labelled: dict[str, JsonValue] = {**params, "label": item.entity.name.lower()}
        if item.entity.kind in ("character", "prop"):
            check_ids.append("appearance")
        if item.entity.kind == "prop":
            check_ids.append("prop_presence")
        if item.entity.kind == "location":
            check_ids.append("geometry")
        for check_id in check_ids:
            threshold = effective.get(check_id, _DEFAULT_THRESHOLD)
            provenance = None
            if check_id == "color" and color_rule is not None:
                threshold = min(1.0, threshold + color_delta)
                provenance = _provenance(color_rule)
            obligations.append(
                Obligation(
                    check_id=check_id,
                    subject_kind="entity_state",
                    subject_id=subject,
                    params=labelled if check_id in ("appearance", "prop_presence") else params,
                    threshold=threshold,
                    provenance=provenance,
                )
            )

    obligations.extend(_rule_obligations(shot, world, typed, generic, effective))
    return ContinuityContract(
        shot_id=shot.shot_id, story_pos=shot.story_pos, obligations=tuple(obligations)
    )


def _rule_obligations(
    shot: Shot,
    world: WorldSnapshot,
    typed: Sequence[ActiveRule],
    generic: Sequence[RuleSnapshot],
    effective: Mapping[str, float],
) -> list[Obligation]:
    scene = shot.story_pos.scene
    obligations: list[Obligation] = []
    for item in typed:
        rule = item.rule
        if isinstance(rule, PropCustody) and rule.scene == scene:
            label = entity_label(world, rule.prop_entity)
            params: dict[str, JsonValue]
            if rule.contains(shot.story_pos):
                params = {
                    "label": label,
                    "holder": entity_label(world, rule.holder_entity),
                    "present": True,
                }
            else:
                params = {"label": label, "present": False}
            obligations.append(
                Obligation(
                    check_id="prop_custody",
                    subject_kind="scene",
                    subject_id=f"{scene}:{item.rule_id}",
                    params=params,
                    threshold=effective.get("prop_custody", _DEFAULT_THRESHOLD),
                    provenance=_provenance(item),
                )
            )
            # a custody condition is judge-only (M7): free text no structured
            # check serves, meaningful only while the prop is in custody
            if rule.condition and rule.contains(shot.story_pos):
                obligations.append(
                    Obligation(
                        check_id="semantic",
                        subject_kind="scene",
                        subject_id=f"{scene}:{item.rule_id}",
                        params={"condition": rule.condition, "label": label},
                        threshold=effective.get("semantic", _DEFAULT_THRESHOLD),
                        provenance=_provenance(item),
                        semantic=True,
                    )
                )
        elif isinstance(rule, AxisOfAction) and rule.scene == scene:
            axis_params: dict[str, JsonValue] = {"mode": rule.anchor.mode}
            if isinstance(rule.anchor, LineBetween):
                axis_params["entity_a"] = entity_label(world, rule.anchor.entity_a)
                axis_params["entity_b"] = entity_label(world, rule.anchor.entity_b)
            obligations.append(
                Obligation(
                    check_id="axis_of_action",
                    subject_kind="scene",
                    subject_id=f"{scene}:{item.rule_id}",
                    params=axis_params,
                    threshold=effective.get("axis_of_action", _DEFAULT_THRESHOLD),
                    provenance=_provenance(item),
                )
            )
        # LightingContinuity lowers as threshold adjustment; StyleLock as
        # style-obligation scoping — neither adds a scene obligation.
    for snapshot in generic:
        obligations.append(
            Obligation(
                check_id=snapshot.kind,
                subject_kind="scene",
                subject_id=str(scene),
                params=dict(snapshot.params),
                threshold=effective.get(snapshot.kind, _DEFAULT_THRESHOLD),
            )
        )
    return obligations
