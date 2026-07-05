"""Score-curve utilities: failing spans and scalar scores."""

import math

import numpy as np
from numpy.typing import NDArray

from raccord.lint.models import FrameSpan

DEFAULT_MIN_CONSECUTIVE = 5
"""Frames a curve must stay below threshold for a dip to become a span."""


def failing_spans(
    curve: NDArray[np.float32], threshold: float, min_consecutive: int
) -> tuple[FrameSpan, ...]:
    """Half-open runs where the curve sits below ``threshold``.

    A run only becomes a span once it lasts at least ``min_consecutive``
    frames — shorter dips are wobble, recorded in the curve but not in
    spans. ``NaN`` frames (no signal) never fail and end any open run.
    """
    spans: list[FrameSpan] = []
    start: int | None = None
    for idx, value in enumerate(curve.tolist()):
        failing = not math.isnan(value) and value < threshold
        if failing:
            if start is None:
                start = idx
        elif start is not None:
            if idx - start >= min_consecutive:
                spans.append((start, idx))
            start = None
    if start is not None and len(curve) - start >= min_consecutive:
        spans.append((start, len(curve)))
    return tuple(spans)


def curve_score(curve: NDArray[np.float32]) -> float:
    """NaN-aware mean of a score curve; 0.0 when there is no data at all."""
    values = curve[~np.isnan(curve)]
    if values.size == 0:
        return 0.0
    return float(values.mean())


def dips_below(curve: NDArray[np.float32], threshold: float) -> bool:
    """True if any frame with signal sits below ``threshold``."""
    values = curve[~np.isnan(curve)]
    return bool(values.size) and bool((values < threshold).any())
