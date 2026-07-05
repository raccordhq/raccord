"""Tail-stability scoring feeding the M2 chain policy (acceptance 4)."""

import numpy as np
import pytest

from raccord.compile.bundle import compile_bundle
from raccord.compile.defaults import load_family_defaults
from raccord.compile.passes import chain_policy
from raccord.core.errors import RaccordError
from raccord.lint.scoring import TailStabilityScorer, tail_stability_scores
from raccord.world.store import WorldStore
from tests.lint.fakes import FakeFixtureFrameExtractor, tail_pairs
from tests.lint.fixtures import FixtureVideo, FrameSpec
from tests.lint.worldbuild import add_character

GRAY = (90, 90, 90)
MORPH = [(200, 40, 40), (40, 200, 40), (40, 40, 200)]

TAIL = 8


def _morphing_tail_video(stable: int = 9) -> FixtureVideo:
    """A clip that ends morphing: ``stable`` gray frames, then 3 wild ones."""
    return FixtureVideo([FrameSpec(GRAY) for _ in range(stable)] + [FrameSpec(c) for c in MORPH])


def test_stable_frames_score_high_and_morphing_frames_low() -> None:
    video = _morphing_tail_video()
    scores = tail_stability_scores(video.render()[-TAIL:])
    assert scores.shape == (TAIL,)
    assert np.all((scores >= 0.0) & (scores <= 1.0))
    # frames 0..3 of the tail are gray surrounded by gray: perfectly calm
    np.testing.assert_allclose(scores[:4], 1.0)
    # the morphing last frames are visibly cheaper than any stable frame
    assert scores[-1] < scores[:4].min()
    assert scores[-2] < scores[:4].min()


def test_single_frame_tail_is_trivially_stable() -> None:
    (frame,) = FixtureVideo([FrameSpec(GRAY)]).render()
    np.testing.assert_allclose(tail_stability_scores([frame]), [1.0])
    with pytest.raises(RaccordError):
        tail_stability_scores([])


def test_scorer_only_scores_the_tail_it_was_built_from() -> None:
    video = _morphing_tail_video()
    scorer = TailStabilityScorer.from_tail(tail_pairs(video, TAIL))
    known = tail_pairs(video, 1)[0][0]
    assert 0.0 <= scorer.score_frame(known) <= 1.0
    with pytest.raises(RaccordError, match="tail"):
        scorer.score_frame(b"never-extracted-frame")


def test_chain_policy_prefers_a_stable_frame_over_the_morphing_tail() -> None:
    """The M2 pass, fed by the M3 scorer, avoids blindly taking the last frame."""
    video = _morphing_tail_video()
    extractor = FakeFixtureFrameExtractor()
    scorer = TailStabilityScorer.from_tail(tail_pairs(video, TAIL))

    unscored_frame, unscored_offset, unscored = chain_policy(
        video.video_bytes, extractor, None, last_n=TAIL
    )
    assert (unscored_offset, unscored) == (0, False)  # last frame: mid-morph

    frame, offset, scored = chain_policy(video.video_bytes, extractor, scorer, last_n=TAIL)
    assert scored
    assert offset > 2  # past all three morphing frames
    assert FixtureVideo.from_bytes(frame).frames[0].base_color == GRAY
    assert frame != unscored_frame


def test_compile_bundle_chains_on_the_scored_frame(store: WorldStore) -> None:
    """Acceptance 4 end-to-end: M2 compile path consumes the M3 scorer."""
    elena_id, _ = add_character(store, "Elena", "elena")
    store.register_model("wan2.x", "checkpoint", "wan-base", "a" * 64)
    parent_shot = store.add_shot("4.1", [elena_id], "wide")
    child_shot = store.add_shot("4.2", [elena_id], "close", parent_shot=parent_shot)

    video = _morphing_tail_video()
    take_id = store.record_take(parent_shot, {"seed": 1}, video.video_bytes)
    defaults = load_family_defaults("wan2.x")

    bundle = compile_bundle(
        project_id="proj",
        shot=store.shot(child_shot),
        world=store.world().at("4.2"),
        profile=defaults.capabilities,
        defaults=defaults,
        registry=store.registry_rows("wan2.x"),
        attempt=0,
        blobs=store.blobs,
        parent_take=store.take(take_id),
        parent_video=video.video_bytes,
        frame_extractor=FakeFixtureFrameExtractor(),
        frame_scorer=TailStabilityScorer.from_tail(tail_pairs(video, TAIL)),
    )

    chain = bundle.chain_frame
    assert chain is not None
    assert chain.scored
    assert chain.source_take_id == take_id
    assert chain.frame_offset_from_end > 2
    chosen = store.blobs.get(chain.blob)
    assert FixtureVideo.from_bytes(chosen).frames[0].base_color == GRAY
