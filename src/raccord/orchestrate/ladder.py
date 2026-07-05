"""Escalation ladder steps 1–2: re-seed, then fault-directed hardening.

Bounded and cheaper-first (blueprint): attempt 2 re-seeds (the attempt index
feeds the seed policy, nothing else changes); attempt 3 additionally passes
a :class:`raccord.compile.models.Hardening` hint derived from the verdict's
first failing ladder-addressable fault. Steps 3–5 (chain-frame substitution,
targeted repair, human) are later milestones — exhausting the budget here is
a normal, visible outcome (``needs_human``), never a silent retry.
"""

from raccord.compile.models import Hardening
from raccord.lint.models import Verdict, split_subject
from raccord.lint.verdict import LADDER_ADDRESSABLE
from raccord.world.view import WorldSnapshot

HARDEN_FROM_ATTEMPT = 3
"""First attempt that carries a hardening hint (attempt 2 is re-seed only)."""

_FALLBACK_ATTRIBUTE = {"identity": "eyes", "color": "lighting"}


def _attribute_for(check_id: str, snapshot: WorldSnapshot, entity_id: str) -> str:
    """v0 fault-directed promotion policy (M5 calibration will refine it).

    Identity faults promote the character's distinguishing marks — the most
    identity-bearing free-form attribute — falling back to eyes when the
    descriptor has none. Color faults promote the location palette.
    """
    entity = next(e for e in snapshot.entities if e.entity_id == entity_id)
    if check_id == "identity":
        marks = getattr(entity.descriptor, "distinguishing_marks", ())
        return "marks" if marks else _FALLBACK_ATTRIBUTE["identity"]
    if check_id == "color":
        return "palette"
    return _FALLBACK_ATTRIBUTE.get(check_id, "marks")


def hardening_for(verdict: Verdict, snapshot: WorldSnapshot, next_attempt: int) -> Hardening | None:
    """The hardening hint for the next attempt, if the ladder calls for one.

    Returns ``None`` for step 1 (plain re-seed) or when no failing result
    is ladder-addressable. Deterministic: the FIRST failing result in the
    verdict's check order drives the hint.
    """
    if next_attempt < HARDEN_FROM_ATTEMPT:
        return None
    for result in verdict.per_check:
        if not result.failing_spans or result.check_id not in LADDER_ADDRESSABLE:
            continue
        entity_id, state_id = split_subject(result.subject_id)
        return Hardening(
            entity_id=entity_id,
            state_id=state_id,
            attribute=_attribute_for(result.check_id, snapshot, entity_id),
        )
    return None
