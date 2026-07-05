"""IdentityCheck: drift localization, assignment, absence, evidence (acceptance 1)."""

import numpy as np
import pytest
from numpy.typing import NDArray

from raccord.core.errors import RaccordError
from raccord.lint.identity import IdentityCheck
from raccord.lint.index import StoreIndex
from raccord.lint.models import Box
from raccord.world.store import WorldStore
from tests.lint.fakes import FakeFaceDetector, FakeFaceEmbedder, FakeVideoReader
from tests.lint.fixtures import FaceSpec, FixtureVideo, FrameSpec
from tests.lint.worldbuild import IDENTITY_THRESHOLD, add_character, contract_for
from tests.world.fakes import prop_descriptor

GRAY = (90, 90, 90)
ELENA_BOX = Box(10, 8, 26, 28)
MARCO_BOX = Box(40, 20, 56, 40)


def _check(**kwargs: object) -> IdentityCheck:
    return IdentityCheck(FakeFaceDetector(), FakeFaceEmbedder(), **kwargs)  # type: ignore[arg-type]


def _frames(video: FixtureVideo) -> list[NDArray[np.uint8]]:
    return list(FakeVideoReader().frames(video.video_bytes))


def _elena_video(drifts: list[float]) -> FixtureVideo:
    return FixtureVideo(
        [FrameSpec(GRAY, (FaceSpec("elena", ELENA_BOX, drift),)) for drift in drifts]
    )


def test_injected_drift_at_frame_47_is_localized_and_named(store: WorldStore) -> None:
    """Acceptance 1: span starts within ±3 of the injected flip; entity named."""
    entity_id, state_id = add_character(store, "Elena", "elena", state_name="rain-soaked")
    store.switch_state_at("4.1", entity_id, state_id)
    shot_id = store.add_shot("4.2", [entity_id], "close")

    drifts = [0.0 if i < 47 else 0.8 for i in range(100)]
    results = _check().run(
        _frames(_elena_video(drifts)), contract_for(store, shot_id), StoreIndex(store)
    )

    (result,) = results
    assert result.check_id == "identity"
    assert result.failing_spans
    start, end = result.failing_spans[0]
    assert abs(start - 47) <= 3
    assert end == 100
    assert "Elena@rain-soaked" in result.diagnosis
    assert f"frame {start}" in result.diagnosis


def test_clean_video_is_stable(store: WorldStore) -> None:
    entity_id, _ = add_character(store, "Elena", "elena")
    shot_id = store.add_shot("1.1", [entity_id], "close")
    results = _check().run(
        _frames(_elena_video([0.0] * 30)), contract_for(store, shot_id), StoreIndex(store)
    )
    (result,) = results
    assert result.failing_spans == ()
    assert result.score > IDENTITY_THRESHOLD
    assert "stable" in result.diagnosis


def test_assignment_blames_only_the_drifting_character(store: WorldStore) -> None:
    elena_id, _ = add_character(store, "Elena", "elena")
    marco_id, _ = add_character(store, "Marco", "marco")
    shot_id = store.add_shot("1.1", [elena_id, marco_id], "medium")
    video = FixtureVideo(
        [
            FrameSpec(
                GRAY,
                (
                    FaceSpec("elena", ELENA_BOX, 0.0),
                    FaceSpec("marco", MARCO_BOX, 0.0 if i < 30 else 0.9),
                ),
            )
            for i in range(60)
        ]
    )
    results = _check().run(_frames(video), contract_for(store, shot_id), StoreIndex(store))
    by_entity = {result.subject_id.split("/")[0]: result for result in results}
    assert set(by_entity) == {elena_id, marco_id}
    assert by_entity[elena_id].failing_spans == ()
    marco_spans = by_entity[marco_id].failing_spans
    assert marco_spans and abs(marco_spans[0][0] - 30) <= 3
    assert "Marco@default" in by_entity[marco_id].diagnosis


def test_assignment_is_by_identity_not_by_position(store: WorldStore) -> None:
    """Track first-seen order deliberately disagrees with obligation order.

    Elena is listed first on the shot (and created first), but MARCO's face
    sits leftmost, so his track opens first. Pairing obligations to tracks
    positionally would blame both characters; cosine assignment blames
    neither.
    """
    elena_id, _ = add_character(store, "Elena", "elena")
    marco_id, _ = add_character(store, "Marco", "marco")
    shot_id = store.add_shot("1.1", [elena_id, marco_id], "medium")
    marco_left = Box(4, 8, 20, 28)
    elena_right = Box(40, 8, 56, 28)
    video = FixtureVideo(
        [
            FrameSpec(GRAY, (FaceSpec("marco", marco_left), FaceSpec("elena", elena_right)))
            for _ in range(20)
        ]
    )
    results = _check().run(_frames(video), contract_for(store, shot_id), StoreIndex(store))
    assert len(results) == 2
    for result in results:
        assert result.failing_spans == ()
        assert result.score > IDENTITY_THRESHOLD


def test_background_face_does_not_steal_the_assignment(store: WorldStore) -> None:
    """An uncontracted stranger opening track 0 must not absorb Elena's obligation."""
    elena_id, _ = add_character(store, "Elena", "elena")
    shot_id = store.add_shot("1.1", [elena_id], "medium")
    stranger_left = Box(4, 8, 20, 28)
    elena_right = Box(40, 8, 56, 28)
    video = FixtureVideo(
        [
            FrameSpec(GRAY, (FaceSpec("stranger", stranger_left), FaceSpec("elena", elena_right)))
            for _ in range(20)
        ]
    )
    results = _check().run(_frames(video), contract_for(store, shot_id), StoreIndex(store))
    (result,) = results
    assert result.failing_spans == ()
    assert result.score > IDENTITY_THRESHOLD


def test_occlusion_gap_is_nan_not_drift(store: WorldStore) -> None:
    """A face turning away for longer than min_consecutive is no signal, not a fault."""
    entity_id, _ = add_character(store, "Elena", "elena")
    shot_id = store.add_shot("1.1", [entity_id], "close")
    specs = [FrameSpec(GRAY, (FaceSpec("elena", ELENA_BOX),)) for _ in range(30)]
    specs[10:17] = [FrameSpec(GRAY)] * 7  # occluded for 7 frames
    results = _check().run(
        _frames(FixtureVideo(specs)), contract_for(store, shot_id), StoreIndex(store)
    )
    (result,) = results
    assert result.failing_spans == ()
    assert bool(np.isnan(result.per_frame[10:17]).all())
    assert result.score > IDENTITY_THRESHOLD


def test_zero_frame_take_is_an_error(store: WorldStore) -> None:
    entity_id, _ = add_character(store, "Elena", "elena")
    shot_id = store.add_shot("1.1", [entity_id], "close")
    with pytest.raises(RaccordError, match="no frames"):
        _check().run([], contract_for(store, shot_id), StoreIndex(store))


def test_short_dip_records_in_curve_but_is_not_a_span(store: WorldStore) -> None:
    entity_id, _ = add_character(store, "Elena", "elena")
    shot_id = store.add_shot("1.1", [entity_id], "close")
    drifts = [0.0] * 40
    drifts[20:22] = [0.7, 0.7]  # dips below threshold for only 2 frames
    results = _check().run(
        _frames(_elena_video(drifts)), contract_for(store, shot_id), StoreIndex(store)
    )
    (result,) = results
    assert result.failing_spans == ()
    assert float(np.nanmin(result.per_frame)) < IDENTITY_THRESHOLD
    assert result.score > IDENTITY_THRESHOLD


def test_contracted_character_never_detected_fails_whole_clip(store: WorldStore) -> None:
    entity_id, _ = add_character(store, "Elena", "elena")
    shot_id = store.add_shot("1.1", [entity_id], "close")
    video = FixtureVideo([FrameSpec(GRAY) for _ in range(20)])
    results = _check().run(_frames(video), contract_for(store, shot_id), StoreIndex(store))
    (result,) = results
    assert result.score == 0.0
    assert result.failing_spans == ((0, 20),)
    assert "never detected" in result.diagnosis


def test_non_character_identity_obligations_are_not_served(store: WorldStore) -> None:
    """Props owe identity obligations too (M2 contract); the face check must
    leave them unchecked rather than judging them with face machinery."""
    elena_id, _ = add_character(store, "Elena", "elena")
    dagger_id = store.create_entity("Dagger", prop_descriptor())
    shot_id = store.add_shot("1.1", [elena_id, dagger_id], "close")
    results = _check().run(
        _frames(_elena_video([0.0] * 10)), contract_for(store, shot_id), StoreIndex(store)
    )
    assert {result.subject_id.split("/")[0] for result in results} == {elena_id}


def test_failing_span_evidence_is_an_annotated_png(store: WorldStore) -> None:
    entity_id, _ = add_character(store, "Elena", "elena")
    shot_id = store.add_shot("1.1", [entity_id], "close")
    check = _check(evidence_store=store.blobs)
    drifts = [0.0 if i < 10 else 0.9 for i in range(30)]
    results = check.run(
        _frames(_elena_video(drifts)), contract_for(store, shot_id), StoreIndex(store)
    )
    (result,) = results
    assert result.evidence, "a failing span must leave visual evidence"
    (frame_idx,) = result.evidence
    start, end = result.failing_spans[0]
    assert start <= frame_idx < end
    assert store.blobs.get(result.evidence[frame_idx]).startswith(b"\x89PNG")
