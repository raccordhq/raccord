"""Synthetic verifier stack: rasterization fidelity and end-to-end self-consistency."""

import numpy as np

from raccord.adapters.fake_backend import FAKE_FAMILY, FakeBackend
from raccord.compile.bundle import compile_bundle
from raccord.compile.contract import build_contract
from raccord.compile.defaults import load_family_defaults
from raccord.core.clips import (
    SyntheticClip,
    SyntheticFace,
    SyntheticFrame,
    decode_clip,
    encode_clip,
    unit_hash_vector,
)
from raccord.lint.models import Box
from raccord.lint.synthetic import (
    SyntheticEmbedder,
    SyntheticFaceDetector,
    SyntheticFaceEmbedder,
    SyntheticVerifier,
    SyntheticVideoReader,
    synthetic_embedders,
    tail_scorer_for,
)
from raccord.world.store import WorldStore
from tests.world.fakes import character_descriptor, prop_descriptor

ELENA_REF = b"synthetic-ref-elena"


def _clip() -> SyntheticClip:
    face = SyntheticFace(2, 8, 15, 40, vector=unit_hash_vector(b"someone"))
    return SyntheticClip(
        fps=16.0,
        frames=tuple(SyntheticFrame(base_color=(60, 70, 80), faces=(face,)) for _ in range(6)),
    )


def test_rasterized_frames_round_trip_through_detector_and_embedder() -> None:
    clip = _clip()
    frames = list(SyntheticVideoReader().frames(encode_clip(clip)))
    assert len(frames) == SyntheticVideoReader().frame_count(encode_clip(clip)) == 6
    detector = SyntheticFaceDetector(clip)
    boxes = detector.detect(frames[3])
    assert boxes == (Box(2, 8, 15, 40),)
    crop = frames[3][boxes[0].y0 : boxes[0].y1, boxes[0].x0 : boxes[0].x1]
    vector = SyntheticFaceEmbedder(clip).embed(crop)
    np.testing.assert_allclose(vector, np.asarray(unit_hash_vector(b"someone")), rtol=1e-6)


def test_reference_embedder_matches_backend_painted_identity() -> None:
    identity = SyntheticEmbedder("identity")
    np.testing.assert_allclose(
        identity.embed_image(ELENA_REF), np.asarray(unit_hash_vector(ELENA_REF)), rtol=1e-6
    )
    appearance = SyntheticEmbedder("appearance")
    assert not np.allclose(appearance.embed_image(ELENA_REF), identity.embed_image(ELENA_REF))


def test_end_to_end_self_consistency_passes(store: WorldStore) -> None:
    """Fake render → synthetic verify: a faithful clip passes its contract."""
    elena = store.create_entity("Elena", character_descriptor())
    elena_state = store.state_id(elena, "default")
    store.add_reference(elena, elena_state, ELENA_REF, "front")
    store.compute_embeddings(elena_state, synthetic_embedders())
    dagger = store.create_entity("Dagger", prop_descriptor())
    dagger_state = store.state_id(dagger, "default")
    store.add_reference(dagger, dagger_state, b"synthetic-ref-dagger", "front")
    store.compute_embeddings(dagger_state, synthetic_embedders())
    store.register_model(FAKE_FAMILY, "checkpoint", "fake-checkpoint", "a" * 64)
    shot_id = store.add_shot("1.1", [elena, dagger], "close")

    shot = store.shot(shot_id)
    world = store.world().at(shot.story_pos)
    defaults = load_family_defaults(FAKE_FAMILY)
    bundle = compile_bundle(
        project_id="proj",
        shot=shot,
        world=world,
        profile=defaults.capabilities,
        defaults=defaults,
        registry=store.registry_rows(FAKE_FAMILY),
        attempt=1,
    )
    backend = FakeBackend(store.blobs)
    draft = backend.collect(backend.submit(backend.lower(bundle)))
    contract = build_contract(shot, world, defaults)

    verdict = SyntheticVerifier(store).verify(draft.video_bytes, contract)
    assert verdict.classification == "pass"
    identity_results = [r for r in verdict.per_check if r.check_id == "identity"]
    assert len(identity_results) == 1  # Elena judged; the prop is not a face subject
    assert identity_results[0].score > 0.99
    assert identity_results[0].failing_spans == ()
    assert verdict.unchecked  # prop identity/color obligations surface honestly
    # M5: appearance and prop presence are served by the synthetic pipeline
    by_check = {(r.check_id, r.subject_id): r for r in verdict.per_check}
    assert by_check[("appearance", f"{elena}/{elena_state}")].score > 0.99
    assert by_check[("appearance", f"{dagger}/{dagger_state}")].score > 0.99
    presence = by_check[("prop_presence", f"{dagger}/{dagger_state}")]
    assert presence.failing_spans == ()
    assert "prop present" in presence.diagnosis
    assert not any(item.startswith("prop_presence:") for item in verdict.unchecked)


def test_end_to_end_missing_prop_is_flagged(store: WorldStore) -> None:
    """M5: a render that omits a contracted prop fails presence end-to-end."""
    elena = store.create_entity("Elena", character_descriptor())
    elena_state = store.state_id(elena, "default")
    store.add_reference(elena, elena_state, ELENA_REF, "front")
    store.compute_embeddings(elena_state, synthetic_embedders())
    dagger = store.create_entity("Dagger", prop_descriptor())
    dagger_state = store.state_id(dagger, "default")
    store.add_reference(dagger, dagger_state, b"synthetic-ref-dagger", "front")
    store.compute_embeddings(dagger_state, synthetic_embedders())
    store.register_model(FAKE_FAMILY, "checkpoint", "fake-checkpoint", "a" * 64)
    rendered_shot = store.add_shot("1.1", [elena], "close")
    contracted_shot = store.add_shot("1.1", [elena, dagger], "close")

    shot = store.shot(rendered_shot)
    world = store.world().at(shot.story_pos)
    defaults = load_family_defaults(FAKE_FAMILY)
    bundle = compile_bundle(
        project_id="proj",
        shot=shot,
        world=world,
        profile=defaults.capabilities,
        defaults=defaults,
        registry=store.registry_rows(FAKE_FAMILY),
        attempt=1,
    )
    backend = FakeBackend(store.blobs)
    draft = backend.collect(backend.submit(backend.lower(bundle)))
    contract = build_contract(store.shot(contracted_shot), world, defaults)

    verdict = SyntheticVerifier(store).verify(draft.video_bytes, contract)
    assert verdict.classification == "fail"  # whole-clip absence is not repairable
    presence = [r for r in verdict.per_check if r.check_id == "prop_presence"]
    assert len(presence) == 1
    assert "missing prop" in presence[0].diagnosis
    assert "never detected" in presence[0].diagnosis
    assert "Dagger@default" in presence[0].diagnosis


def test_packless_prop_surfaces_unchecked_not_failing(store: WorldStore) -> None:
    """M5: a prop with no reference pack cannot be painted — unchecked, honestly."""
    elena = store.create_entity("Elena", character_descriptor())
    elena_state = store.state_id(elena, "default")
    store.add_reference(elena, elena_state, ELENA_REF, "front")
    store.compute_embeddings(elena_state, synthetic_embedders())
    dagger = store.create_entity("Dagger", prop_descriptor())
    dagger_state = store.state_id(dagger, "default")
    store.register_model(FAKE_FAMILY, "checkpoint", "fake-checkpoint", "a" * 64)
    shot_id = store.add_shot("1.1", [elena, dagger], "close")

    shot = store.shot(shot_id)
    world = store.world().at(shot.story_pos)
    defaults = load_family_defaults(FAKE_FAMILY)
    bundle = compile_bundle(
        project_id="proj",
        shot=shot,
        world=world,
        profile=defaults.capabilities,
        defaults=defaults,
        registry=store.registry_rows(FAKE_FAMILY),
        attempt=1,
    )
    backend = FakeBackend(store.blobs)
    draft = backend.collect(backend.submit(backend.lower(bundle)))
    contract = build_contract(shot, world, defaults)

    verdict = SyntheticVerifier(store).verify(draft.video_bytes, contract)
    assert verdict.classification == "pass"
    assert f"prop_presence:{dagger}/{dagger_state}" in verdict.unchecked
    assert f"appearance:{dagger}/{dagger_state}" in verdict.unchecked


def test_tail_scorer_scores_extractor_encoded_frames(store: WorldStore) -> None:
    """The scorer's byte keys match SyntheticFrameExtractor's output exactly."""
    from raccord.adapters.fake_backend import SyntheticFrameExtractor

    clip = _clip()
    video = encode_clip(clip)
    scorer = tail_scorer_for(video, count=4)
    for encoded in SyntheticFrameExtractor().extract_last_frames(video, 4):
        assert 0.0 <= scorer.score_frame(encoded) <= 1.0
    stable_clip = decode_clip(video)
    assert stable_clip.frames[0] == stable_clip.frames[-1]  # identical frames: calm tail
