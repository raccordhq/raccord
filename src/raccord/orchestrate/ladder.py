"""Escalation ladder steps 1–3: re-seed, harden, substitute the chain frame.

Bounded and cheaper-first (blueprint): attempt 2 re-seeds (the attempt index
feeds the seed policy, nothing else changes); attempt 3 additionally passes
a :class:`raccord.compile.models.Hardening` hint derived from the verdict's
first failing ladder-addressable fault. Step 3 (M5) fires once attempts are
exhausted on a CHAINED shot whose used chain frame scored poorly: the shot
re-enqueues at the SAME attempt (the seed must not move — the retry bundle
differs only in ``chain_frame``) with the next-best tail candidate, bounded
by the candidate count and the GPU budget. Steps 4–5 (targeted repair,
human) are later milestones — exhausting the budget here is a normal,
visible outcome (``needs_human``), never a silent retry.
"""

from collections.abc import Sequence

from raccord.compile.models import Hardening
from raccord.compile.passes import chain_candidate_order
from raccord.lint.models import Verdict, split_subject
from raccord.lint.verdict import LADDER_ADDRESSABLE
from raccord.world.view import WorldSnapshot

HARDEN_FROM_ATTEMPT = 3
"""First attempt that carries a hardening hint (attempt 2 is re-seed only)."""

POOR_TAIL_SCORE = 0.8
"""Tail-stability score below which the used chain frame counts as poor.

Scores are neighbor color-feature similarity in ``[0, 1]``; a calm tail
scores near 1.0. Only a poorly-scoring seam justifies step 3 — a failure
downstream of a good chain frame is not the chain frame's fault.
"""


def chain_substitution_rank(scores: Sequence[float], used_rank: int) -> int | None:
    """Ladder step 3 decision: the next-best chain rank, or ``None``.

    Substitution is indicated when the candidate actually used (at
    ``used_rank`` in :func:`raccord.compile.passes.chain_candidate_order`)
    scored poorly AND a next-best candidate remains. Pure and deterministic.

    Args:
        scores: Tail-candidate stability scores, extraction order.
        used_rank: Rank the failing take chained on (0 = best).
    """
    order = chain_candidate_order(scores)
    if not 0 <= used_rank < len(order):
        return None
    if float(scores[order[used_rank]]) >= POOR_TAIL_SCORE:
        return None
    next_rank = used_rank + 1
    if next_rank >= len(order):
        return None
    return next_rank


_FALLBACK_ATTRIBUTE = {"identity": "eyes", "color": "lighting"}


def _attribute_for(check_id: str, snapshot: WorldSnapshot, entity_id: str) -> str:
    """v0 fault-directed promotion policy (M5 calibration will refine it).

    Identity faults promote the character's distinguishing marks — the most
    identity-bearing free-form attribute — falling back to eyes when the
    descriptor has none. Color faults promote the location palette.
    Appearance and prop-presence faults (M5) promote the entity's most
    distinguishing attribute: marks/hair for characters, the free-form
    distinguishing list or category for props.
    """
    entity = next(e for e in snapshot.entities if e.entity_id == entity_id)
    if check_id == "identity":
        marks = getattr(entity.descriptor, "distinguishing_marks", ())
        return "marks" if marks else _FALLBACK_ATTRIBUTE["identity"]
    if check_id == "color":
        return "palette"
    if check_id in ("appearance", "prop_presence"):
        if entity.kind == "prop":
            distinguishing = getattr(entity.descriptor, "distinguishing", ())
            return "distinguishing" if distinguishing else "category"
        marks = getattr(entity.descriptor, "distinguishing_marks", ())
        return "marks" if marks else "hair"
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
        if "/" not in result.subject_id:
            continue  # scene-level fault (e.g. prop custody): re-seed only
        entity_id, state_id = split_subject(result.subject_id)
        return Hardening(
            entity_id=entity_id,
            state_id=state_id,
            attribute=_attribute_for(result.check_id, snapshot, entity_id),
        )
    return None
