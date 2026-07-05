"""Continuity contracts: per-shot verifiable obligations, compiled not authored."""

from collections.abc import Sequence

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
) -> ContinuityContract:
    """Compile the shot's obligations from entities on screen plus rules.

    Every non-style entity state owes identity and color obligations; style
    entities owe a style lock; active world rules map to scene-level
    obligations. Thresholds come from family defaults (calibration later).

    Args:
        shot: The shot intent.
        world: Snapshot resolved at the shot's story position (I4).
        defaults: Family defaults carrying per-check thresholds.
        rules: Rule overrides; defaults to the snapshot's active rules.
    """
    resolved = resolve_entities(shot, world)
    active_rules = world.rules if rules is None else tuple(rules)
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
                    threshold=defaults.thresholds.get("style", _DEFAULT_THRESHOLD),
                )
            )
            continue
        for check_id in ("identity", "color"):
            obligations.append(
                Obligation(
                    check_id=check_id,
                    subject_kind="entity_state",
                    subject_id=subject,
                    params=params,
                    threshold=defaults.thresholds.get(check_id, _DEFAULT_THRESHOLD),
                )
            )
    for rule in active_rules:
        obligations.append(
            Obligation(
                check_id=rule.kind,
                subject_kind="scene",
                subject_id=str(shot.story_pos.scene),
                params=dict(rule.params),
                threshold=defaults.thresholds.get(rule.kind, _DEFAULT_THRESHOLD),
            )
        )
    return ContinuityContract(
        shot_id=shot.shot_id, story_pos=shot.story_pos, obligations=tuple(obligations)
    )
