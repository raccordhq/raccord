"""Ports used by the compiler's chain policy (I5).

Frame decoding and scoring involve video/ML machinery; the compiler only
sees these Protocols. Real implementations land behind adapters (extraction)
and the M3 linter (scoring); tests use deterministic fakes.
"""

from collections.abc import Sequence
from typing import Protocol


class FrameExtractor(Protocol):
    """Decodes trailing frames of a rendered clip."""

    def extract_last_frames(self, video_bytes: bytes, count: int) -> Sequence[bytes]:
        """Return up to ``count`` trailing frames as PNG bytes, oldest first."""
        ...


class FrameScorer(Protocol):
    """Scores a candidate chain frame; higher is better (real scores in M3)."""

    def score_frame(self, frame_png: bytes) -> float:
        """Quality/stability score for one frame."""
        ...
