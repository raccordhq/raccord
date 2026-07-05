"""Pass 3: framing-aware reference selection within the backend budget."""

from collections.abc import Sequence

from raccord.compile.models import CapabilityProfile, Hardening, ResolvedEntity
from raccord.core.ids import BlobRef
from raccord.world.shots import Framing

_HARDENED_DETAIL_WEIGHT = 2.0  # above every framing weight: detail refs win

_ROLE_WEIGHTS: dict[Framing, dict[str, float]] = {
    "close": {
        "front": 1.0,
        "detail": 0.9,
        "three_quarter": 0.6,
        "profile": 0.5,
        "full_body": 0.2,
    },
    "medium": {
        "three_quarter": 1.0,
        "front": 0.8,
        "profile": 0.6,
        "full_body": 0.5,
        "detail": 0.3,
    },
    "wide": {
        "full_body": 1.0,
        "three_quarter": 0.6,
        "profile": 0.5,
        "front": 0.3,
        "detail": 0.1,
    },
}


def select_references(
    resolved: Sequence[ResolvedEntity],
    framing: Framing,
    profile: CapabilityProfile,
    hardening: Hardening | None = None,
) -> tuple[BlobRef, ...]:
    """Top-k reference images by (framing → role) weight, within budget.

    Deterministic: equal weights break ties on ascending blob hash, and a
    blob appearing in several packs keeps its best score once. A hardening
    hint (ladder step 2) boosts ``detail``-role references of the hardened
    entity state above every framing weight — the fault-directed swap
    toward more specific references.
    """
    weights = _ROLE_WEIGHTS[framing]
    best: dict[str, float] = {}
    for item in resolved:
        hardened = (
            hardening is not None
            and item.entity.entity_id == hardening.entity_id
            and item.state.state_id == hardening.state_id
        )
        for ref in item.state.references:
            weight = weights[ref.role]
            if hardened and ref.role == "detail":
                weight = _HARDENED_DETAIL_WEIGHT
            if best.get(ref.blob_ref, -1.0) < weight:
                best[ref.blob_ref] = weight
    ranked = sorted(best.items(), key=lambda kv: (-kv[1], kv[0]))
    return tuple(BlobRef(sha) for sha, _ in ranked[: profile.reference_budget])
