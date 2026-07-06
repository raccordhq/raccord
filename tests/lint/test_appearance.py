"""AppearanceStyleCheck: wardrobe mutation, style wobble, absence (M5)."""

import numpy as np
import pytest
from numpy.typing import NDArray

from raccord.core.errors import RaccordError
from raccord.lint.appearance import AppearanceStyleCheck
from raccord.lint.index import StoreIndex
from raccord.lint.models import Box
from raccord.world.store import WorldStore
from tests.lint.fakes import FakeAppearanceEmbedder, FakeObjectDetector, FakeVideoReader
from tests.lint.fixtures import FixtureVideo, FrameSpec, ObjectSpec, StyleSpec
from tests.lint.worldbuild import (
    APPEARANCE_THRESHOLD,
    STYLE_THRESHOLD,
    add_character,
    add_prop,
    add_style,
    contract_for,
)

GRAY = (90, 90, 90)
ELENA_BOX = Box(10, 8, 26, 28)
SWORD_BOX = Box(30, 10, 38, 30)


def _check(**kwargs: object) -> AppearanceStyleCheck:
    return AppearanceStyleCheck(
        FakeObjectDetector(),
        FakeAppearanceEmbedder(),
        **kwargs,  # type: ignore[arg-type]
    )


def _frames(video: FixtureVideo) -> list[NDArray[np.uint8]]:
    return list(FakeVideoReader().frames(video.video_bytes))


def _subject_video(label: str, drifts: list[float], box: Box = ELENA_BOX) -> FixtureVideo:
    return FixtureVideo(
        [FrameSpec(GRAY, objects=(ObjectSpec(label, box, drift),)) for drift in drifts]
    )


def test_wardrobe_mutation_is_localized_and_named(store: WorldStore) -> None:
    """M5 acceptance: appearance drift span starts at the injected flip."""
    entity_id, _ = add_character(store, "Elena", "elena")
    shot_id = store.add_shot("4.2", [entity_id], "close")

    drifts = [0.0 if i < 47 else 0.8 for i in range(100)]
    results = _check().run(
        _frames(_subject_video("elena", drifts)), contract_for(store, shot_id), StoreIndex(store)
    )

    (result,) = results
    assert result.check_id == "appearance"
    assert result.failing_spans
    start, end = result.failing_spans[0]
    assert abs(start - 47) <= 3
    assert end == 100
    assert "appearance drift" in result.diagnosis
    assert "Elena@default" in result.diagnosis
    assert f"frame {start}" in result.diagnosis


def test_stable_appearance_passes(store: WorldStore) -> None:
    entity_id, _ = add_character(store, "Elena", "elena")
    shot_id = store.add_shot("1.1", [entity_id], "close")
    results = _check().run(
        _frames(_subject_video("elena", [0.0] * 30)),
        contract_for(store, shot_id),
        StoreIndex(store),
    )
    (result,) = results
    assert result.failing_spans == ()
    assert result.score > APPEARANCE_THRESHOLD
    assert "appearance stable" in result.diagnosis


def test_missing_subject_scores_zero_over_full_clip(store: WorldStore) -> None:
    """M5 acceptance matrix: a never-materialized subject is a failure."""
    entity_id, _ = add_character(store, "Elena", "elena")
    shot_id = store.add_shot("1.1", [entity_id], "close")
    video = FixtureVideo([FrameSpec(GRAY) for _ in range(20)])
    results = _check().run(_frames(video), contract_for(store, shot_id), StoreIndex(store))
    (result,) = results
    assert result.score == 0.0
    assert result.failing_spans == ((0, 20),)
    assert "never detected" in result.diagnosis


def test_occlusion_gap_stays_nan_and_does_not_fail(store: WorldStore) -> None:
    entity_id, _ = add_character(store, "Elena", "elena")
    shot_id = store.add_shot("1.1", [entity_id], "close")
    video = FixtureVideo(
        [
            FrameSpec(GRAY, objects=(ObjectSpec("elena", ELENA_BOX),))
            if i < 10 or i >= 20
            else FrameSpec(GRAY)
            for i in range(30)
        ]
    )
    results = _check().run(_frames(video), contract_for(store, shot_id), StoreIndex(store))
    (result,) = results
    assert result.failing_spans == ()
    assert np.isnan(result.per_frame[15])
    assert result.score > APPEARANCE_THRESHOLD


def test_prop_reskin_is_caught(store: WorldStore) -> None:
    """M5 acceptance matrix: prop appearance drift flags like wardrobe."""
    entity_id, _ = add_prop(store, "Sword", "sword")
    shot_id = store.add_shot("2.1", [entity_id], "medium")
    drifts = [0.0] * 10 + [0.9] * 20
    results = _check().run(
        _frames(_subject_video("sword", drifts, box=SWORD_BOX)),
        contract_for(store, shot_id),
        StoreIndex(store),
    )
    by_check = {result.check_id: result for result in results}
    result = by_check["appearance"]
    assert result.failing_spans
    assert result.failing_spans[0][0] in range(10 - 3, 10 + 4)
    assert "Sword@default" in result.diagnosis


def test_style_wobble_is_localized_and_named(store: WorldStore) -> None:
    """M5 acceptance: full-frame style drift against the project Style vector."""
    add_style(store, "Noir", "noir")
    entity_id, _ = add_character(store, "Elena", "elena")
    shot_id = store.add_shot("3.1", [entity_id], "wide")
    video = FixtureVideo(
        [
            FrameSpec(
                GRAY,
                objects=(ObjectSpec("elena", ELENA_BOX),),
                style=StyleSpec("noir", 0.0 if i < 30 else 0.8),
            )
            for i in range(60)
        ]
    )
    results = _check().run(_frames(video), contract_for(store, shot_id), StoreIndex(store))
    by_check = {result.check_id: result for result in results}
    style = by_check["style"]
    assert style.failing_spans
    start, end = style.failing_spans[0]
    assert abs(start - 30) <= 3
    assert end == 60
    assert "style wobble" in style.diagnosis
    assert "Noir@default" in style.diagnosis
    # the co-present character's appearance is untouched by the style wobble
    assert by_check["appearance"].failing_spans == ()


def test_stable_style_passes(store: WorldStore) -> None:
    add_style(store, "Noir", "noir")
    entity_id, _ = add_character(store, "Elena", "elena")
    shot_id = store.add_shot("3.1", [entity_id], "wide")
    video = FixtureVideo(
        [
            FrameSpec(GRAY, objects=(ObjectSpec("elena", ELENA_BOX),), style=StyleSpec("noir", 0.1))
            for _ in range(20)
        ]
    )
    results = _check().run(_frames(video), contract_for(store, shot_id), StoreIndex(store))
    style = {result.check_id: result for result in results}["style"]
    assert style.failing_spans == ()
    assert style.score > STYLE_THRESHOLD
    assert "style consistent" in style.diagnosis


def test_unserved_contracts_return_empty(store: WorldStore) -> None:
    from tests.lint.worldbuild import add_location

    entity_id, _ = add_location(store, "Alley", (40, 44, 48))
    shot_id = store.add_shot("1.1", [entity_id], "wide")
    video = FixtureVideo([FrameSpec(GRAY) for _ in range(5)])
    results = _check().run(_frames(video), contract_for(store, shot_id), StoreIndex(store))
    assert results == ()


def test_empty_frames_raise(store: WorldStore) -> None:
    entity_id, _ = add_character(store, "Elena", "elena")
    shot_id = store.add_shot("1.1", [entity_id], "close")
    with pytest.raises(RaccordError, match="no frames"):
        _check().run([], contract_for(store, shot_id), StoreIndex(store))


def test_evidence_rendered_for_failing_spans(store: WorldStore) -> None:
    entity_id, _ = add_character(store, "Elena", "elena")
    shot_id = store.add_shot("1.1", [entity_id], "close")
    drifts = [0.0] * 10 + [0.9] * 20
    check = AppearanceStyleCheck(
        FakeObjectDetector(), FakeAppearanceEmbedder(), evidence_store=store.blobs
    )
    results = check.run(
        _frames(_subject_video("elena", drifts)), contract_for(store, shot_id), StoreIndex(store)
    )
    (result,) = results
    assert result.evidence
    (frame_idx,) = result.evidence.keys()
    start, end = result.failing_spans[0]
    assert start <= frame_idx < end
    assert store.blobs.get(result.evidence[frame_idx]).startswith(b"\x89PNG")
