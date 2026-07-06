"""Continuity contracts: per-shot verifiable obligations, compiled not authored."""

from collections.abc import Mapping, Sequence

from pydantic import JsonValue

from raccord.compile.models import ContinuityContract, FamilyDefaults, Obligation
from raccord.compile.passes import resolve_entities
from raccord.world.shots import Shot
from raccord.world.view import RuleSnapshot, WorldSnapshot

_DEFAULT_THRESHOLD = 0.5


def build_contract(
    shot: Shot,
    world: WorldSnapshot,
    defaults: FamilyDefaults,
    rules: Sequence[RuleSnapshot] | None = None,
    thresholds: Mapping[str, float] | None = None,
) -> ContinuityContract:
    """Compile the shot's obligations from entities on screen plus rules.

    Every non-style entity state owes identity and color obligations;
    characters and props additionally owe an appearance obligation and props
    a presence obligation (M5), both carrying a ``label`` param the detector
    is queried with; style entities owe a style lock; active world rules map
    to scene-level obligations.

    Args:
        shot: The shot intent.
        world: Snapshot resolved at the shot's story position (I4).
        defaults: Family defaults carrying per-check thresholds.
        rules: Rule overrides; defaults to the snapshot's active rules.
        thresholds: Calibrated per-check thresholds (M5); ``None`` falls
            back to the family defaults. Whatever mapping is used here is
            snapshot into the contract's obligations, so verdicts judged
            against it stay interpretable after calibration moves on.
    """
    resolved = resolve_entities(shot, world)
    active_rules = world.rules if rules is None else tuple(rules)
    effective = defaults.thresholds if thresholds is None else thresholds
    obligations: list[Obligation] = []
    for item in resolved:
        subject = f"{item.entity.entity_id}/{item.state.state_id}"
        params: dict[str, JsonValue] = {
            "entity": item.entity.name,
            "state": item.state.name,
        }
        if item.entity.kind == "style":
            obligations.append(
                Obligation(
                    check_id="style",
                    subject_kind="style",
                    subject_id=subject,
                    params=params,
                    threshold=effective.get("style", _DEFAULT_THRESHOLD),
                )
            )
            continue
        check_ids = ["identity", "color"]
        labelled: dict[str, JsonValue] = {**params, "label": item.entity.name.lower()}
        if item.entity.kind in ("character", "prop"):
            check_ids.append("appearance")
        if item.entity.kind == "prop":
            check_ids.append("prop_presence")
        for check_id in check_ids:
            obligations.append(
                Obligation(
                    check_id=check_id,
                    subject_kind="entity_state",
                    subject_id=subject,
                    params=labelled if check_id in ("appearance", "prop_presence") else params,
                    threshold=effective.get(check_id, _DEFAULT_THRESHOLD),
                )
            )
    for rule in active_rules:
        obligations.append(
            Obligation(
                check_id=rule.kind,
                subject_kind="scene",
                subject_id=str(shot.story_pos.scene),
                params=dict(rule.params),
                threshold=effective.get(rule.kind, _DEFAULT_THRESHOLD),
            )
        )
    return ContinuityContract(
        shot_id=shot.shot_id, story_pos=shot.story_pos, obligations=tuple(obligations)
    )
