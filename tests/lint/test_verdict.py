"""VerdictEngine: the classification matrix (acceptance 3) and persistence."""

import numpy as np
import pytest

from raccord.core.errors import RaccordError
from raccord.lint.color import ColorLightingCheck
from raccord.lint.identity import IdentityCheck
from raccord.lint.index import COLOR_SUMMARY_KEY, StoreIndex
from raccord.lint.models import Box, CheckResult, Verdict
from raccord.lint.verdict import VerdictEngine, persist_verdict
from raccord.world.store import WorldStore
from tests.lint.fakes import FakeFaceDetector, FakeFaceEmbedder, FakeVideoReader
from tests.lint.fixtures import FaceSpec, FixtureVideo, FrameSpec
from tests.lint.worldbuild import add_character, add_location, contract_for
from tests.world.fakes import style_descriptor

GRAY = (90, 90, 90)
WARM = (150, 90, 40)
ELENA_BOX = Box(10, 8, 26, 28)

TOTAL = 60


def _shot(store: WorldStore) -> str:
    elena_id, _ = add_character(store, "Elena", "elena")
    location_id, _ = add_location(store, "Alley", GRAY)
    return store.add_shot("4.2", [elena_id, location_id], "medium")


def _video(drifts: list[float], colors: list[tuple[int, int, int]] | None = None) -> FixtureVideo:
    palette = colors if colors is not None else [GRAY] * len(drifts)
    return FixtureVideo(
        [
            FrameSpec(color, (FaceSpec("elena", ELENA_BOX, drift),))
            for drift, color in zip(drifts, palette, strict=True)
        ]
    )


def _verdict(store: WorldStore, shot_id: str, video: FixtureVideo) -> Verdict:
    frames = list(FakeVideoReader().frames(video.video_bytes))
    contract = contract_for(store, shot_id)
    index = StoreIndex(store)
    results = [
        *IdentityCheck(FakeFaceDetector(), FakeFaceEmbedder()).run(frames, contract, index),
        *ColorLightingCheck().run(frames, contract, index),
    ]
    return VerdictEngine().fuse(results, contract)


def test_clean_take_passes(store: WorldStore) -> None:
    verdict = _verdict(store, _shot(store), _video([0.0] * TOTAL))
    assert verdict.classification == "pass"
    assert verdict.unchecked  # Elena's color obligation has no serving check (v0)
    assert "unchecked" in verdict.diagnosis


def test_small_localized_identity_fault_is_repairable(store: WorldStore) -> None:
    drifts = [0.0] * TOTAL
    drifts[20:29] = [0.8] * 9  # 9 of 60 frames = 15% — inside the repair window
    verdict = _verdict(store, _shot(store), _video(drifts))
    assert verdict.classification == "repairable"
    assert "identity drift for Elena@default from frame 20" in verdict.diagnosis


def test_whole_clip_fault_fails(store: WorldStore) -> None:
    verdict = _verdict(store, _shot(store), _video([0.8] * TOTAL))
    assert verdict.classification == "fail"


def test_sub_threshold_wobble_passes_with_warnings(store: WorldStore) -> None:
    drifts = [0.0] * TOTAL
    drifts[30:32] = [0.7, 0.7]  # dips below threshold, too short for a span
    verdict = _verdict(store, _shot(store), _video(drifts))
    assert verdict.classification == "pass_with_warnings"
    assert "wobble" in verdict.diagnosis


def test_localized_color_fault_is_repairable_too(store: WorldStore) -> None:
    colors = [GRAY] * TOTAL
    colors[40:48] = [WARM] * 8
    verdict = _verdict(store, _shot(store), _video([0.0] * TOTAL, colors))
    assert verdict.classification == "repairable"
    assert "color shift" in verdict.diagnosis


def test_non_ladder_fault_is_never_repairable(store: WorldStore) -> None:
    """A localized fault on a check outside the escalation ladder must fail."""
    elena_id, _ = add_character(store, "Elena", "elena")
    store.create_entity("FilmLook", style_descriptor())
    shot_id = store.add_shot("1.1", [elena_id], "close")
    contract = contract_for(store, shot_id)
    style = next(ob for ob in contract.obligations if ob.check_id == "style")
    curve = np.ones(TOTAL, dtype=np.float32)
    curve[10:20] = 0.0
    fake_style_result = CheckResult(
        check_id="style",
        subject_id=style.subject_id,
        per_frame=curve,
        score=float(curve.mean()),
        failing_spans=((10, 20),),  # localized, but not ladder-addressable
        diagnosis="style lock broken",
    )
    verdict = VerdictEngine().fuse([fake_style_result], contract)
    assert verdict.classification == "fail"


def test_score_only_failure_on_a_ladder_check_is_not_repairable(store: WorldStore) -> None:
    """Failing the mean score with no localizable span cannot go to the ladder.

    Reachable in practice via scattered sub-span dips that drag the mean
    under threshold without any run reaching min_consecutive frames.
    """
    elena_id, _ = add_character(store, "Elena", "elena")
    shot_id = store.add_shot("1.1", [elena_id], "close")
    contract = contract_for(store, shot_id)
    identity_ob = next(ob for ob in contract.obligations if ob.check_id == "identity")
    # 4-frame dips separated by single good frames: no span, mean 0.2 < 0.62
    curve = np.asarray(([0.0] * 4 + [1.0]) * 4, dtype=np.float32)
    scattered = CheckResult(
        check_id="identity",
        subject_id=identity_ob.subject_id,
        per_frame=curve,
        score=float(curve.mean()),
        failing_spans=(),
        diagnosis="scattered identity flicker",
    )
    verdict = VerdictEngine().fuse([scattered], contract)
    assert verdict.classification == "fail"


def test_duplicate_results_for_one_obligation_are_rejected(store: WorldStore) -> None:
    shot_id = _shot(store)
    video = _video([0.0] * 10)
    frames = list(FakeVideoReader().frames(video.video_bytes))
    contract = contract_for(store, shot_id)
    results = IdentityCheck(FakeFaceDetector(), FakeFaceEmbedder()).run(
        frames, contract, StoreIndex(store)
    )
    with pytest.raises(RaccordError, match="duplicate"):
        VerdictEngine().fuse([*results, *results], contract)


def test_persist_verdict_round_trips_and_feeds_sibling_stats(store: WorldStore) -> None:
    shot_id = _shot(store)
    take_id = store.record_take(shot_id, {"seed": 1}, _video([0.0] * TOTAL).video_bytes)
    verdict = _verdict(store, shot_id, _video([0.0] * TOTAL))

    verdict_id = persist_verdict(store, take_id, verdict)

    (stored,) = store.verdicts_for_take(take_id)
    assert stored.verdict_id == verdict_id
    assert stored.classification == "pass"
    checks = stored.scores["checks"]
    assert isinstance(checks, list) and len(checks) == len(verdict.per_check)
    assert stored.scores["unchecked"] == list(verdict.unchecked)
    summary = stored.scores[COLOR_SUMMARY_KEY]
    assert isinstance(summary, list) and len(summary) > 0
    # the persisted summary is exactly what sibling stats aggregate
    stats = StoreIndex(store).sibling_color_stats(scene=4, exclude_shot_id="other")
    assert stats is not None and stats.count == 1
    np.testing.assert_allclose(stats.mean, np.asarray(summary, dtype=np.float32))
