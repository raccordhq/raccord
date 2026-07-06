"""Bundle assembly: run the fixed passes, emit the hashed ConditioningBundle."""

from collections.abc import Sequence

from pydantic import JsonValue

from raccord.compile.identity import build_identity_block
from raccord.compile.models import (
    CapabilityProfile,
    ChainFrame,
    ConditioningBundle,
    FamilyDefaults,
    Hardening,
)
from raccord.compile.passes import chain_policy, derive_seed, resolve_adapters, resolve_entities
from raccord.compile.ports import FrameExtractor, FrameScorer
from raccord.compile.references import select_references
from raccord.compile.rulelower import carrying_phrases, scene_hints, split_rules
from raccord.core.errors import RaccordError
from raccord.core.hashing import content_hash
from raccord.core.ids import content_id
from raccord.world.blobstore import BlobStore
from raccord.world.shots import Motion, Shot
from raccord.world.store import RegistryRow, TakeRecord
from raccord.world.view import WorldSnapshot


def compile_bundle(
    *,
    project_id: str,
    shot: Shot,
    world: WorldSnapshot,
    profile: CapabilityProfile,
    defaults: FamilyDefaults,
    registry: Sequence[RegistryRow],
    attempt: int,
    blobs: BlobStore | None = None,
    parent_take: TakeRecord | None = None,
    parent_video: bytes | None = None,
    frame_extractor: FrameExtractor | None = None,
    frame_scorer: FrameScorer | None = None,
    hardening: Hardening | None = None,
    chain_rank: int = 0,
) -> ConditioningBundle:
    """Compile one shot's conditioning deterministically (I2, I6).

    Active world rules lower into the conditioning too (M6): custody spans
    append canonical holding-phrases to their holder's identity block, and
    axis/lighting rules append scene hint tokens to the motion block — all
    template-mediated, all from the snapshot the bundle already pins.

    Args:
        project_id: Stable project identity (feeds the seed policy).
        shot: The shot intent.
        world: World snapshot resolved AT the shot's story position (I4).
        profile: Backend capability profile (reference budget etc.).
        defaults: Family defaults (sampler, negative block, thresholds).
        registry: Model registry rows for the family.
        attempt: Explicit attempt index (I7): re-seeds derive from it.
        blobs: Blob store; required only when chaining (stores the frame).
        parent_take: The accepted take of ``shot.parent_shot``, if chaining.
        parent_video: That take's output bytes.
        frame_extractor: Decodes trailing frames; required when chaining.
        frame_scorer: Scores candidate frames; ``None`` → last frame,
            flagged unscored.
        hardening: Ladder step-2 hint: promote the failing attribute in the
            subject's identity block and prefer its ``detail`` references.
            Recorded in the take manifest by the orchestrator so rerender
            recompiles faithfully (I2).
        chain_rank: Ladder step-3 hint (M5): chain on the ``rank``-th best
            tail candidate instead of the best. The seed is untouched (the
            attempt stays the same), so the bundle differs from the rank-0
            bundle only in ``chain_frame``. Recorded in the take manifest
            like ``hardening``.

    Raises:
        RaccordError: On story-position mismatch (I4), incomplete chaining
            inputs, or a chain rank given without a parent to chain from.
    """
    resolved = resolve_entities(shot, world)
    typed_rules, _ = split_rules(world.rules)
    carrying = carrying_phrases(world, typed_rules, shot.story_pos)
    identity_blocks = tuple(
        build_identity_block(
            item,
            defaults.family,
            promote=(
                hardening.attribute
                if hardening is not None
                and item.entity.entity_id == hardening.entity_id
                and item.state.state_id == hardening.state_id
                else None
            ),
            carrying=carrying.get(item.entity.entity_id, ()),
        )
        for item in resolved
    )
    references = select_references(resolved, shot.framing, profile, hardening=hardening)
    adapters = resolve_adapters(resolved, registry, defaults.family)

    chain: ChainFrame | None = None
    if parent_take is not None:
        if shot.parent_shot is None:
            raise RaccordError("parent_take given but the shot declares no parent_shot")
        if parent_take.shot_id != shot.parent_shot:
            raise RaccordError(
                f"parent_take belongs to shot {parent_take.shot_id!r}, "
                f"but the shot chains from {shot.parent_shot!r}"
            )
        if parent_video is None or frame_extractor is None or blobs is None:
            raise RaccordError("chaining requires parent_video, frame_extractor, and a blob store")
        if content_id(parent_video) != parent_take.output_blob.sha256:
            raise RaccordError(
                "parent_video bytes do not match the parent take's output blob; "
                "chain provenance would lie (I2/I3)"
            )
        if not profile.supports_i2v:
            raise RaccordError(f"family {defaults.family!r} does not support I2V chaining")
        frame, offset, scored = chain_policy(
            parent_video, frame_extractor, frame_scorer, rank=chain_rank
        )
        chain = ChainFrame(
            blob=blobs.put(frame),
            source_take_id=parent_take.take_id,
            frame_offset_from_end=offset,
            scored=scored,
        )
    elif shot.parent_shot is not None:
        raise RaccordError(
            f"shot chains from {shot.parent_shot!r}; compile requires its accepted parent_take"
        )
    elif chain_rank != 0:
        raise RaccordError("chain_rank given but the shot has no parent to chain from")

    seed = derive_seed(
        project_id, shot.shot_id, [item.state.state_id for item in resolved], attempt
    )
    hints = scene_hints(world, typed_rules, shot.story_pos.scene)
    return ConditioningBundle(
        model_family=defaults.family,
        story_pos=shot.story_pos,
        world_version=world.world_version,
        identity_blocks=identity_blocks,
        motion_block="; ".join((render_motion(shot.motion), *hints)),
        negative_block=defaults.negative_block,
        references=references,
        adapters=adapters,
        chain_frame=chain,
        seed=seed,
        sampler_params=defaults.sampler,
    )


def render_motion(motion: Motion) -> str:
    """Canonical motion wording from the closed vocabulary (I6).

    The user picks enums on the shot; only the compiler turns them into
    text, exactly like identity blocks.
    """
    return f"camera: {motion.move.replace('_', ' ')} ({motion.speed})"


def bundle_hash(bundle: ConditioningBundle) -> str:
    """sha256 over the canonical JSON of the bundle (I2)."""
    return content_hash(bundle.model_dump(mode="json"))


def build_manifest(
    shot: Shot,
    bundle: ConditioningBundle,
    template_id: str,
    template_version: int,
    backend_graph_hash: str,
) -> dict[str, JsonValue]:
    """Reproducibility manifest for a take: everything rerender needs."""
    return {
        "world_version": {
            "event_count": bundle.world_version.event_count,
            "log_hash": bundle.world_version.log_hash,
        },
        "shot_hash": content_hash(shot.model_dump(mode="json")),
        "bundle_hash": bundle_hash(bundle),
        "template_id": template_id,
        "template_version": template_version,
        # a lossless list, not a name-keyed dict: names are display labels
        # and must never be able to collapse two pinned hashes (I2/I3)
        "model_hashes": [
            {
                "name": pin.name,
                "role": pin.role,
                "entity_id": pin.entity_id,
                "content_hash": pin.content_hash,
                "weight": pin.weight,
            }
            for pin in bundle.adapters
        ],
        "seed": bundle.seed,
        "sampler": bundle.sampler_params.model_dump(mode="json"),
        "backend_graph_hash": backend_graph_hash,
    }
