"""Compiler passes 1, 4, 5, 6: entity resolution, adapter stack, chain, seed."""

from collections.abc import Sequence

from raccord.compile.models import AdapterPin, ResolvedEntity
from raccord.compile.ports import FrameExtractor, FrameScorer
from raccord.core.errors import (
    DuplicateError,
    EntityNotFoundError,
    MissingModelError,
    RaccordError,
)
from raccord.core.hashing import canonical_json, sha256_hex
from raccord.world.shots import Shot
from raccord.world.store import RegistryRow
from raccord.world.view import WorldSnapshot

_BASE_ROLES = frozenset({"checkpoint", "vae", "text_encoder"})
_ADAPTER_ROLES = frozenset({"lora", "embedding"})


def resolve_entities(shot: Shot, world: WorldSnapshot) -> tuple[ResolvedEntity, ...]:
    """Pass 1: the shot's entities with their story-position-active states (I4).

    Style entities are project-wide (blueprint): every shot conditions on
    them whether or not the shot lists them explicitly.

    Raises:
        RaccordError: If the snapshot was not resolved at the shot's story
            position (two-clocks rule), or the shot lists an entity twice.
        EntityNotFoundError: If the shot names an unknown entity.
    """
    if world.story_pos != shot.story_pos:
        raise RaccordError(
            f"world snapshot resolved at {world.story_pos}, shot sits at {shot.story_pos}; "
            "the compiler must query the world as-of the shot's story position (I4)"
        )
    by_id = {entity.entity_id: entity for entity in world.entities}
    picked: dict[str, ResolvedEntity] = {}
    for entity_id in shot.entities:
        if entity_id in picked:
            raise RaccordError(f"shot lists entity {entity_id!r} twice")
        if entity_id not in by_id:
            raise EntityNotFoundError(entity_id)
        entity = by_id[entity_id]
        picked[entity_id] = ResolvedEntity(entity=entity, state=entity.active_state())
    for entity in world.entities:
        if entity.kind == "style" and entity.entity_id not in picked:
            picked[entity.entity_id] = ResolvedEntity(entity=entity, state=entity.active_state())
    return tuple(sorted(picked.values(), key=lambda item: item.entity.entity_id))


def resolve_adapters(
    resolved: Sequence[ResolvedEntity],
    registry: Sequence[RegistryRow],
    family: str,
) -> tuple[AdapterPin, ...]:
    """Pass 4: pin base models plus per-entity adapters by content hash (I2).

    Base rows (checkpoint/vae/text_encoder, not entity-bound) always pin;
    lora/embedding rows pin when bound to an entity on screen.

    Raises:
        MissingModelError: If the family has no pinned checkpoint, or a
            matched row is registered without a content hash.
    """
    entity_ids = {item.entity.entity_id for item in resolved}
    pins = []
    for row in registry:
        if row.family != family:
            continue
        is_base = row.role in _BASE_ROLES and row.entity_id is None
        is_adapter = row.role in _ADAPTER_ROLES and row.entity_id in entity_ids
        if not (is_base or is_adapter):
            continue
        if not row.content_hash:
            raise MissingModelError(f"{row.role} {row.name!r} is registered without a content hash")
        pins.append(
            AdapterPin(
                name=row.name,
                role=row.role,
                content_hash=row.content_hash,
                weight=row.weight,
                entity_id=row.entity_id,
            )
        )
    if not any(pin.role == "checkpoint" for pin in pins):
        raise MissingModelError(f"no checkpoint pinned for family {family!r}")
    for role in sorted(_BASE_ROLES):
        matches = [pin.name for pin in pins if pin.role == role]
        if len(matches) > 1:
            raise DuplicateError(
                f"family {family!r} pins {len(matches)} {role} rows ({matches}); "
                "exactly one base model per role may be registered"
            )
    return tuple(sorted(pins, key=lambda pin: (pin.role, pin.entity_id or "", pin.name)))


CHAIN_TAIL_CANDIDATES = 8
"""Trailing parent-take frames considered as chain-frame candidates."""


def chain_candidate_order(scores: Sequence[float]) -> tuple[int, ...]:
    """Candidate frame indices best-first: score descending, ties to the later frame.

    The single ranking both :func:`chain_policy` and the M5 ladder's
    chain-frame substitution consult, so "rank k" means the same frame on
    both sides.
    """
    return tuple(sorted(range(len(scores)), key=lambda i: (scores[i], i), reverse=True))


def chain_policy(
    video_bytes: bytes,
    extractor: FrameExtractor,
    scorer: FrameScorer | None,
    last_n: int = CHAIN_TAIL_CANDIDATES,
    rank: int = 0,
) -> tuple[bytes, int, bool]:
    """Pass 5: choose the chain frame from a parent take's trailing frames.

    Returns ``(frame_bytes, offset_from_end, scored)``. With a scorer the
    ``rank``-th best frame wins (rank 0 = highest score, ties go to the
    later frame) — ranks above 0 are the M5 ladder's chain-frame
    substitution; without a scorer the last frame is used and flagged
    unscored.

    Raises:
        RaccordError: If the extractor yields nothing, a non-zero rank is
            requested without a scorer, or ``rank`` exhausts the candidates.
    """
    frames = list(extractor.extract_last_frames(video_bytes, last_n))
    if not frames:
        raise RaccordError("frame extractor returned no frames")
    if scorer is None:
        if rank != 0:
            raise RaccordError("chain-frame substitution requires a frame scorer")
        return frames[-1], 0, False
    scores = [scorer.score_frame(frame) for frame in frames]
    order = chain_candidate_order(scores)
    if not 0 <= rank < len(order):
        raise RaccordError(
            f"chain rank {rank} exhausts the {len(order)} tail candidate(s) of the parent take"
        )
    best = order[rank]
    return frames[best], len(frames) - 1 - best, True


def derive_seed(project_id: str, shot_id: str, state_ids: Sequence[str], attempt: int) -> int:
    """Pass 6: stable 64-bit seed; ``attempt`` is explicit, never random (I7).

    The state-id set is sorted, so seed identity does not depend on the
    order entities were listed on the shot.
    """
    digest = sha256_hex(
        canonical_json(
            {
                "project": project_id,
                "shot": shot_id,
                "states": sorted(state_ids),
                "attempt": attempt,
            }
        )
    )
    return int(digest[:16], 16)
