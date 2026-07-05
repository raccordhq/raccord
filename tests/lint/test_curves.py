"""Curve utilities: NaN semantics and exact span boundaries are load-bearing.

The NaN rule matters end-to-end: identity curves go NaN where a face is
occluded, and "no signal" must never count as failing (nor extend a run).
"""

import numpy as np

from raccord.lint.curves import curve_score, dips_below, failing_spans

K = 5
THRESHOLD = 0.6

LOW = 0.2
HIGH = 0.9


def _curve(values: list[float]) -> np.ndarray:
    return np.asarray(values, dtype=np.float32)


def test_exactly_min_consecutive_frames_is_a_span() -> None:
    curve = _curve([HIGH] * 3 + [LOW] * K + [HIGH] * 3)
    assert failing_spans(curve, THRESHOLD, K) == ((3, 3 + K),)


def test_one_frame_short_of_min_consecutive_is_not_a_span() -> None:
    curve = _curve([HIGH] * 3 + [LOW] * (K - 1) + [HIGH] * 3)
    assert failing_spans(curve, THRESHOLD, K) == ()
    assert dips_below(curve, THRESHOLD)  # the wobble still shows in the curve


def test_run_reaching_the_end_of_the_curve_closes() -> None:
    curve = _curve([HIGH] * 3 + [LOW] * K)
    assert failing_spans(curve, THRESHOLD, K) == ((3, 3 + K),)


def test_nan_never_fails_and_ends_an_open_run() -> None:
    # two 4-frame dips separated by a NaN: neither reaches K on its own
    curve = _curve([LOW] * 4 + [float("nan")] + [LOW] * 4)
    assert failing_spans(curve, THRESHOLD, K) == ()
    # two 5-frame dips separated by a NaN: two distinct spans, NaN in neither
    curve = _curve([LOW] * 5 + [float("nan")] + [LOW] * 5)
    assert failing_spans(curve, THRESHOLD, K) == ((0, 5), (6, 11))


def test_all_nan_curve_has_no_spans_no_dips_and_zero_score() -> None:
    curve = np.full(10, np.nan, dtype=np.float32)
    assert failing_spans(curve, THRESHOLD, K) == ()
    assert not dips_below(curve, THRESHOLD)
    assert curve_score(curve) == 0.0


def test_curve_score_ignores_nan_frames() -> None:
    curve = _curve([0.8, float("nan"), 0.4])
    assert abs(curve_score(curve) - 0.6) < 1e-6
