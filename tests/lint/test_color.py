"""ColorLightingCheck: span localization, canon + sibling refs (acceptance 2)."""

import numpy as np
import pytest
from numpy.typing import NDArray
from pydantic import JsonValue

from raccord.core.errors import RaccordError
from raccord.lint.color import ColorLightingCheck
from raccord.lint.features import color_features
from raccord.lint.identity import IdentityCheck
from raccord.lint.index import COLOR_SUMMARY_KEY, StoreIndex
from raccord.lint.models import Box
from raccord.world.store import WorldStore
from tests.lint.fakes import FakeFaceDetector, FakeFaceEmbedder, FakeVideoReader
from tests.lint.fixtures import FaceSpec, FixtureVideo, FrameSpec, solid_frame
from tests.lint.worldbuild import COLOR_THRESHOLD, add_character, add_location, contract_for

GRAY = (90, 90, 90)
WARM = (150, 90, 40)
ELENA_BOX = Box(10, 8, 26, 28)


def _frames(video: FixtureVideo) -> list[NDArray[np.uint8]]:
    return list(FakeVideoReader().frames(video.video_bytes))


def _video(colors: list[tuple[int, int, int]], with_face: bool = True) -> FixtureVideo:
    faces = (FaceSpec("elena", ELENA_BOX),) if with_face else ()
    return FixtureVideo([FrameSpec(color, faces) for color in colors])


def _shot(store: WorldStore, pos: str = "4.2") -> str:
    elena_id, _ = add_character(store, "Elena", "elena")
    location_id, _ = add_location(store, "Alley", GRAY)
    return store.add_shot(pos, [elena_id, location_id], "medium")


def test_injected_color_shift_over_60_to_90_is_localized(store: WorldStore) -> None:
    """Acceptance 2: the failing span covers the injected tonal excursion."""
    shot_id = _shot(store)
    colors = [GRAY] * 60 + [WARM] * 31 + [GRAY] * 9  # shift over frames 60..90
    results = ColorLightingCheck().run(
        _frames(_video(colors)), contract_for(store, shot_id), StoreIndex(store)
    )
    (result,) = results
    assert result.check_id == "color"
    assert len(result.failing_spans) == 1
    start, end = result.failing_spans[0]
    assert abs(start - 60) <= 3
    assert abs(end - 91) <= 3
    assert "color shift" in result.diagnosis
    assert f"frame {start}" in result.diagnosis


def test_clean_fixture_passes_both_checks(store: WorldStore) -> None:
    """Acceptance 2: the clean fixture passes color AND identity."""
    shot_id = _shot(store)
    frames = _frames(_video([GRAY] * 40))
    contract = contract_for(store, shot_id)
    index = StoreIndex(store)

    (color_result,) = ColorLightingCheck().run(frames, contract, index)
    assert color_result.failing_spans == ()
    assert color_result.score >= COLOR_THRESHOLD
    assert "consistent" in color_result.diagnosis

    (identity_result,) = IdentityCheck(FakeFaceDetector(), FakeFaceEmbedder()).run(
        frames, contract, index
    )
    assert identity_result.failing_spans == ()


def test_tonal_jump_against_passing_siblings_is_flagged(store: WorldStore) -> None:
    """A take can match location canon yet jump away from its scene siblings."""
    shot_id = _shot(store, pos="4.2")
    # a passing sibling take in scene 4 whose persisted summary is WARM
    elena_id = store.entity_id("Elena")
    sibling_shot = store.add_shot("4.1", [elena_id], "medium")
    sibling_take = store.record_take(sibling_shot, {}, b"sibling-video")
    warm_summary: list[JsonValue] = [float(v) for v in color_features(solid_frame(WARM))]
    store.record_verdict(sibling_take, "pass", {COLOR_SUMMARY_KEY: warm_summary})

    results = ColorLightingCheck().run(
        _frames(_video([GRAY] * 20)), contract_for(store, shot_id), StoreIndex(store)
    )
    (result,) = results
    assert result.failing_spans == ((0, 20),)
    assert "siblings" in result.diagnosis


def test_summary_is_the_mean_frame_features(store: WorldStore) -> None:
    """A two-color clip: the summary must be the mean, not any single frame."""
    shot_id = _shot(store)
    frames = _frames(_video([GRAY] * 5 + [WARM] * 5, with_face=False))
    (result,) = ColorLightingCheck().run(frames, contract_for(store, shot_id), StoreIndex(store))
    assert result.summary is not None
    gray_features = color_features(solid_frame(GRAY))
    warm_features = color_features(solid_frame(WARM))
    np.testing.assert_allclose(result.summary, (gray_features + warm_features) / 2, atol=1e-6)
    assert not np.allclose(result.summary, gray_features)
    assert not np.allclose(result.summary, warm_features)


def test_zero_frame_take_is_an_error(store: WorldStore) -> None:
    shot_id = _shot(store)
    with pytest.raises(RaccordError, match="no frames"):
        ColorLightingCheck().run([], contract_for(store, shot_id), StoreIndex(store))


def test_character_color_obligations_are_not_served(store: WorldStore) -> None:
    """Character/prop color obligations (wardrobe palette etc.) are v0-unchecked."""
    elena_id, _ = add_character(store, "Elena", "elena")
    shot_id = store.add_shot("1.1", [elena_id], "close")
    results = ColorLightingCheck().run(
        _frames(_video([GRAY] * 10)), contract_for(store, shot_id), StoreIndex(store)
    )
    assert results == ()
