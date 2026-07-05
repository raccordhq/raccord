"""FakeBackend: deterministic synthetic clips, reference conditioning, chaining."""

import pytest

from raccord.adapters.fake_backend import (
    FAKE_FAMILY,
    FakeBackend,
    SyntheticFrameExtractor,
)
from raccord.compile.bundle import compile_bundle
from raccord.compile.defaults import load_family_defaults
from raccord.compile.models import ConditioningBundle
from raccord.core.clips import decode_clip, unit_hash_vector
from raccord.core.errors import RaccordError
from raccord.core.storypos import StoryPos
from raccord.world.store import RegistryRow, WorldStore
from tests.compile.fakes import entity_snapshot, make_shot, snapshot_for
from tests.world.fakes import character_descriptor

ELENA_REF = b"synthetic-ref-elena"


def _fake_checkpoint() -> RegistryRow:
    return RegistryRow(
        model_id="reg-fake",
        family=FAKE_FAMILY,
        role="checkpoint",
        name="fake-checkpoint",
        content_hash="a" * 64,
        entity_id=None,
        weight=1.0,
        capabilities={},
    )


def _bundle(store: WorldStore, attempt: int = 1) -> ConditioningBundle:
    ref = store.blobs.put(ELENA_REF)
    elena = entity_snapshot("e1", "Elena", character_descriptor(), refs=[(ref.sha256, "front")])
    pos = StoryPos(1, 1)
    return compile_bundle(
        project_id="proj",
        shot=make_shot(["e1"], pos, framing="close"),
        world=snapshot_for([elena], pos),
        profile=load_family_defaults(FAKE_FAMILY).capabilities,
        defaults=load_family_defaults(FAKE_FAMILY),
        registry=[_fake_checkpoint()],
        attempt=attempt,
    )


def test_lower_submit_collect_is_deterministic(store: WorldStore) -> None:
    backend = FakeBackend(store.blobs)
    bundle = _bundle(store)
    job_a = backend.lower(bundle)
    job_b = backend.lower(bundle)
    assert job_a.graph_hash == job_b.graph_hash
    assert job_a.bundle_hash == job_b.bundle_hash

    draft = backend.collect(backend.submit(job_a))
    again = backend.collect(backend.submit(job_b))
    assert draft.video_bytes == again.video_bytes
    assert draft.runtime_stats["gpu_seconds"] == 30.0
    assert draft.backend_graph_hash == job_a.graph_hash


def test_clip_paints_one_face_per_reference_with_hash_identity(store: WorldStore) -> None:
    backend = FakeBackend(store.blobs)
    draft = backend.collect(backend.submit(backend.lower(_bundle(store))))
    clip = decode_clip(draft.video_bytes)
    assert len(clip.frames) == load_family_defaults(FAKE_FAMILY).sampler.frames
    for frame in clip.frames:
        (face,) = frame.faces
        assert face.vector == unit_hash_vector(ELENA_REF)


def test_different_attempts_render_different_backgrounds(store: WorldStore) -> None:
    backend = FakeBackend(store.blobs)
    first = decode_clip(
        backend.collect(backend.submit(backend.lower(_bundle(store, 1)))).video_bytes
    )
    second = decode_clip(
        backend.collect(backend.submit(backend.lower(_bundle(store, 2)))).video_bytes
    )
    assert first.frames[0].base_color != second.frames[0].base_color  # re-seed is visible


def test_collect_unknown_handle_raises(store: WorldStore) -> None:
    backend = FakeBackend(store.blobs)
    handle = backend.submit(backend.lower(_bundle(store)))
    stranger = handle.model_copy(update={"job_id": "0" * 64})
    with pytest.raises(RaccordError, match="unknown fake job"):
        backend.collect(stranger)


def test_frame_extractor_round_trips_single_frame_clips(store: WorldStore) -> None:
    backend = FakeBackend(store.blobs)
    draft = backend.collect(backend.submit(backend.lower(_bundle(store))))
    tail = SyntheticFrameExtractor().extract_last_frames(draft.video_bytes, 4)
    assert len(tail) == 4
    source = decode_clip(draft.video_bytes)
    for encoded, expected in zip(tail, source.frames[-4:], strict=True):
        single = decode_clip(encoded)
        assert single.frames == (expected,)
