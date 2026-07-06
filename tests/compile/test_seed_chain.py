"""Passes 5 and 6: chain policy (acceptance 3) and seed policy (I7)."""

import pytest

from raccord.compile.passes import chain_candidate_order, chain_policy, derive_seed
from raccord.core.errors import RaccordError
from tests.compile.fakes import FakeFrameExtractor, FakeFrameScorer

VIDEO = b"synthetic-parent-video"


# --- seed policy -------------------------------------------------------------


def test_seed_is_stable() -> None:
    a = derive_seed("proj", "shot-1", ["s1", "s2"], attempt=0)
    b = derive_seed("proj", "shot-1", ["s1", "s2"], attempt=0)
    assert a == b


def test_seed_ignores_state_order() -> None:
    assert derive_seed("proj", "shot-1", ["s2", "s1"], 0) == derive_seed(
        "proj", "shot-1", ["s1", "s2"], 0
    )


def test_seed_varies_with_each_input() -> None:
    base = derive_seed("proj", "shot-1", ["s1"], 0)
    assert derive_seed("proj", "shot-1", ["s1"], 1) != base
    assert derive_seed("proj", "shot-2", ["s1"], 0) != base
    assert derive_seed("proj", "shot-1", ["s2"], 0) != base
    assert derive_seed("other", "shot-1", ["s1"], 0) != base


def test_seed_fits_in_64_bits() -> None:
    for attempt in range(20):
        assert 0 <= derive_seed("proj", "shot-1", ["s1"], attempt) < 2**64


# --- chain policy ------------------------------------------------------------


def test_no_scorer_falls_back_to_last_frame_unscored() -> None:
    extractor = FakeFrameExtractor()
    frame, offset, scored = chain_policy(VIDEO, extractor, scorer=None, last_n=8)
    assert frame == extractor.extract_last_frames(VIDEO, 8)[-1]
    assert offset == 0
    assert scored is False


def test_scorer_picks_argmax_deterministically() -> None:
    extractor = FakeFrameExtractor()
    scorer = FakeFrameScorer()
    frames = extractor.extract_last_frames(VIDEO, 8)
    scores = [scorer.score_frame(f) for f in frames]
    expected_index = max(range(len(frames)), key=lambda i: (scores[i], i))

    frame, offset, scored = chain_policy(VIDEO, extractor, scorer, last_n=8)
    assert frame == frames[expected_index]
    assert offset == len(frames) - 1 - expected_index
    assert scored is True
    assert chain_policy(VIDEO, extractor, scorer, last_n=8) == (frame, offset, scored)


def test_empty_extraction_rejected() -> None:
    class EmptyExtractor:
        def extract_last_frames(self, video_bytes: bytes, count: int) -> list[bytes]:
            return []

    with pytest.raises(RaccordError, match="no frames"):
        chain_policy(VIDEO, EmptyExtractor(), scorer=None)


# --- chain-frame substitution (M5 ladder step 3) -------------------------------


def test_rank_walks_the_candidate_order() -> None:
    extractor = FakeFrameExtractor()
    scorer = FakeFrameScorer()
    frames = extractor.extract_last_frames(VIDEO, 8)
    scores = [scorer.score_frame(f) for f in frames]
    order = chain_candidate_order(scores)

    for rank in range(len(frames)):
        frame, offset, scored = chain_policy(VIDEO, extractor, scorer, last_n=8, rank=rank)
        assert frame == frames[order[rank]]
        assert offset == len(frames) - 1 - order[rank]
        assert scored is True


def test_candidate_order_breaks_ties_toward_later_frames() -> None:
    assert chain_candidate_order([0.5, 0.9, 0.5, 0.9]) == (3, 1, 2, 0)


def test_rank_beyond_candidates_rejected() -> None:
    with pytest.raises(RaccordError, match="exhausts"):
        chain_policy(VIDEO, FakeFrameExtractor(), FakeFrameScorer(), last_n=8, rank=8)


def test_rank_without_scorer_rejected() -> None:
    with pytest.raises(RaccordError, match="requires a frame scorer"):
        chain_policy(VIDEO, FakeFrameExtractor(), scorer=None, rank=1)
