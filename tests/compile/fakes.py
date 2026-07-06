"""Deterministic fakes and snapshot builders for compiler tests (I5)."""

import hashlib
from collections.abc import Sequence

from raccord.compile.models import ResolvedEntity
from raccord.core.hashing import sha256_hex
from raccord.core.storypos import StoryPos
from raccord.world.descriptors import Descriptor
from raccord.world.shots import Framing, Motion, Shot
from raccord.world.store import RegistryRow
from raccord.world.view import (
    EntitySnapshot,
    ReferenceSnapshot,
    RuleSnapshot,
    StateSnapshot,
    WorldSnapshot,
    WorldVersion,
)


class FakeFrameExtractor:
    """Frames deterministically derived from the video bytes."""

    def extract_last_frames(self, video_bytes: bytes, count: int) -> list[bytes]:
        head = hashlib.sha256(video_bytes).hexdigest()[:12]
        return [f"frame:{head}:{i}".encode("ascii") for i in range(count)]


class FakeFrameScorer:
    """Score deterministically derived from the frame bytes."""

    def score_frame(self, frame_png: bytes) -> float:
        return int(hashlib.sha256(frame_png).hexdigest()[:8], 16) / 0xFFFFFFFF


def ref_hash(tag: str) -> str:
    """A stable fake blob hash for a tag."""
    return sha256_hex(tag.encode("utf-8"))


def entity_snapshot(
    entity_id: str,
    name: str,
    descriptor: Descriptor,
    refs: Sequence[tuple[str, str]] = (),
) -> EntitySnapshot:
    """One-state entity snapshot; ``refs`` are (blob_hash, role) pairs."""
    state = StateSnapshot(
        state_id=f"{entity_id}-s0",
        name="default",
        references=tuple(ReferenceSnapshot(blob_ref=sha, role=role, note="") for sha, role in refs),
    )
    return EntitySnapshot(
        entity_id=entity_id,
        name=name,
        kind=descriptor.kind,
        descriptor=descriptor,
        states=(state,),
        active_state_id=state.state_id,
    )


def resolved(entity: EntitySnapshot) -> ResolvedEntity:
    return ResolvedEntity(entity=entity, state=entity.active_state())


def snapshot_for(
    entities: Sequence[EntitySnapshot],
    pos: StoryPos,
    rules: Sequence[RuleSnapshot] = (),
    version_tag: str = "v0",
) -> WorldSnapshot:
    """Hand-built snapshot (bypasses the store for pure compiler tests)."""
    return WorldSnapshot(
        story_pos=pos,
        world_version=WorldVersion(
            event_count=len(entities), log_hash=sha256_hex(version_tag.encode("utf-8"))
        ),
        entities=tuple(sorted(entities, key=lambda e: e.entity_id)),
        rules=tuple(rules),
    )


def make_shot(
    entities: Sequence[str],
    pos: StoryPos,
    framing: Framing = "close",
    motion: Motion | None = None,
    parent_shot: str | None = None,
) -> Shot:
    return Shot(
        shot_id="shot-1",
        story_pos=pos,
        entities=tuple(entities),
        framing=framing,
        motion=motion if motion is not None else Motion(move="push_in", speed="slow"),
        parent_shot=parent_shot,
    )


def checkpoint_row(
    name: str = "wan-base", content_hash: str = "a" * 64, family: str = "wan2.x"
) -> RegistryRow:
    return RegistryRow(
        model_id=f"reg-{name}",
        family=family,
        role="checkpoint",
        name=name,
        content_hash=content_hash,
        entity_id=None,
        weight=1.0,
        capabilities={},
    )


def lora_row(
    entity_id: str,
    name: str = "identity-lora",
    weight: float = 0.8,
    content_hash: str = "b" * 64,
    family: str = "wan2.x",
) -> RegistryRow:
    return RegistryRow(
        model_id=f"reg-{name}",
        family=family,
        role="lora",
        name=name,
        content_hash=content_hash,
        entity_id=entity_id,
        weight=weight,
        capabilities={},
    )
