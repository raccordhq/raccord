"""Escalation ladder steps 1–4: re-seed, harden, substitute, repair.

Bounded and cheaper-first (blueprint): attempt 2 re-seeds (the attempt index
feeds the seed policy, nothing else changes); attempt 3 additionally passes
a :class:`raccord.compile.models.Hardening` hint derived from the verdict's
first failing ladder-addressable fault. Step 3 (M5) fires once attempts are
exhausted on a CHAINED shot whose used chain frame scored poorly: the shot
re-enqueues at the SAME attempt (the seed must not move — the retry bundle
differs only in ``chain_frame``) with the next-best tail candidate, bounded
by the candidate count and the GPU budget. Step 4 (M7) schedules a targeted
repair pass when a registered repairer covers the fault kind and the
failing spans stay localized; ``repair_first`` kinds (color by default —
a color match is cheaper than a re-roll) repair BEFORE re-rolling. Step 5
(human) stays a normal, visible outcome (``needs_human``), never a silent
retry.
"""

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass

from raccord.compile.models import Hardening
from raccord.compile.passes import chain_candidate_order
from raccord.lint.models import FrameSpan, Verdict, split_subject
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


REPAIR_KIND_BY_CHECK: Mapping[str, str] = {
    "identity": "identity",
    "prop_presence": "prop",
    "prop_custody": "prop",
    "color": "color",
}
"""Which repair port family serves which failing check (blueprint step 4).

Identity faults → face restore/identity swap; prop faults → localized
inpaint; tonal faults → scene-referred color match. Appearance and style
faults have no targeted repair — a wobbling look is a re-roll concern.
"""

DEFAULT_MAX_REPAIR_FRACTION = 0.2
"""Repair-localization gate: failing spans must cover less of the clip.

Deliberately stricter than the verdict engine's repairable ceiling (0.25):
faults between the two re-roll but are never patched — a repair that large
is a new render wearing provenance.
"""


@dataclass(frozen=True, slots=True)
class RepairPolicy:
    """Ladder step 4 knobs (M7).

    ``repair_first`` fault kinds repair BEFORE re-rolling (color by
    default: a color match is cheaper than a re-roll); everything else
    repairs only once steps 1–3 are exhausted.
    """

    repair_first: tuple[str, ...] = ("color",)
    max_repair_fraction: float = DEFAULT_MAX_REPAIR_FRACTION


@dataclass(frozen=True, slots=True)
class RepairPlan:
    """What one repair job would fix: fault kind, spans, failing subjects."""

    kind: str
    spans: tuple[FrameSpan, ...]
    subjects: tuple[str, ...]


def _merge_spans(covered: Collection[int]) -> tuple[FrameSpan, ...]:
    """Merge covered frame indices into maximal half-open spans."""
    spans: list[FrameSpan] = []
    start: int | None = None
    previous = -2
    for idx in sorted(covered):
        if start is None:
            start = previous = idx
            continue
        if idx == previous + 1:
            previous = idx
            continue
        spans.append((start, previous + 1))
        start = previous = idx
    if start is not None:
        spans.append((start, previous + 1))
    return tuple(spans)


def repair_plan(
    verdict: Verdict, policy: RepairPolicy, registered: Collection[str]
) -> RepairPlan | None:
    """Ladder step 4 decision: the repair one job would run, or ``None``.

    Deterministic: fault kinds are considered in the verdict's check order;
    the first kind that has a registered repairer AND whose failing spans
    stay under the policy's localization gate wins. One plan repairs one
    fault kind — a mixed-fault take that also needs a re-roll is not worth
    patching first.

    Args:
        verdict: The ``repairable`` verdict being escalated.
        policy: Span-localization gate (and repair_first, decided upstream).
        registered: Fault kinds a repairer is registered for.
    """
    by_kind: dict[str, list[tuple[FrameSpan, ...]]] = {}
    subjects_by_kind: dict[str, list[str]] = {}
    totals: dict[str, int] = {}
    order: list[str] = []
    for result in verdict.per_check:
        if not result.failing_spans:
            continue
        kind = REPAIR_KIND_BY_CHECK.get(result.check_id)
        if kind is None:
            continue
        if kind not in by_kind:
            order.append(kind)
        by_kind.setdefault(kind, []).append(result.failing_spans)
        subjects_by_kind.setdefault(kind, []).append(result.subject_id)
        totals[kind] = max(totals.get(kind, 0), int(result.per_frame.shape[0]))
    for kind in order:
        if kind not in registered:
            continue
        total = totals[kind]
        covered = {
            idx
            for spans in by_kind[kind]
            for start, end in spans
            for idx in range(start, min(end, total))
        }
        if total == 0 or len(covered) / total >= policy.max_repair_fraction:
            continue
        subjects = tuple(sorted({subject for subject in subjects_by_kind[kind] if "/" in subject}))
        return RepairPlan(kind=kind, spans=_merge_spans(covered), subjects=subjects)
    return None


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
