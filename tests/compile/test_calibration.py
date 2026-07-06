"""Calibration v1 (M5): bounded, monotone, convergent — property-tested."""

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import JsonValue

from raccord.compile.calibration import (
    CALIBRATION_LIMIT,
    CALIBRATION_STEP,
    CalibrationEvent,
    Direction,
    calibrated_thresholds,
    events_from_history,
)
from raccord.world.store import (
    FeedbackAction,
    FeedbackRecord,
    VerdictClassification,
    VerdictRecord,
)

DEFAULTS = {"identity": 0.62, "color": 0.8, "appearance": 0.55}

DIRECTIONS: tuple[Direction, ...] = ("loosen", "tighten", "confirm")

EVENTS = st.lists(
    st.builds(
        CalibrationEvent,
        check_id=st.sampled_from([*sorted(DEFAULTS), "unknown"]),
        direction=st.sampled_from(DIRECTIONS),
    ),
    max_size=60,
)


# --- properties (M5 acceptance) -------------------------------------------------


@given(EVENTS)
def test_bounded_within_family_limit(events: list[CalibrationEvent]) -> None:
    """No feedback stream can take a threshold past default ± limit."""
    result = calibrated_thresholds(DEFAULTS, events)
    for check_id, default in DEFAULTS.items():
        assert abs(result[check_id] - default) <= CALIBRATION_LIMIT + 1e-9
        assert 0.0 <= result[check_id] <= 1.0


@given(EVENTS, st.sampled_from(sorted(DEFAULTS)), st.sampled_from(DIRECTIONS))
def test_one_event_moves_one_check_by_at_most_one_step(
    events: list[CalibrationEvent], check_id: str, direction: Direction
) -> None:
    before = calibrated_thresholds(DEFAULTS, events)
    after = calibrated_thresholds(DEFAULTS, [*events, CalibrationEvent(check_id, direction)])
    assert abs(after[check_id] - before[check_id]) <= CALIBRATION_STEP + 1e-9
    for other in DEFAULTS:
        if other != check_id:
            assert after[other] == before[other]


@given(EVENTS, st.sampled_from(sorted(DEFAULTS)))
def test_monotone_in_the_feedback_signal(events: list[CalibrationEvent], check_id: str) -> None:
    """An extra override never raises a threshold; an extra reject never lowers it."""
    base = calibrated_thresholds(DEFAULTS, events)
    loosened = calibrated_thresholds(DEFAULTS, [*events, CalibrationEvent(check_id, "loosen")])
    tightened = calibrated_thresholds(DEFAULTS, [*events, CalibrationEvent(check_id, "tighten")])
    assert loosened[check_id] <= base[check_id]
    assert tightened[check_id] >= base[check_id]


@given(st.sampled_from(sorted(DEFAULTS)), st.sampled_from(DIRECTIONS))
def test_constant_stream_converges_to_a_fixed_point(check_id: str, direction: Direction) -> None:
    """A consistent synthetic feedback stream settles and stays settled."""
    stream = [CalibrationEvent(check_id, direction)] * 50
    settled = calibrated_thresholds(DEFAULTS, stream)
    assert calibrated_thresholds(DEFAULTS, [*stream, CalibrationEvent(check_id, direction)]) == (
        settled
    )
    default = DEFAULTS[check_id]
    if direction == "loosen":
        assert settled[check_id] == pytest.approx(default - CALIBRATION_LIMIT)
    elif direction == "tighten":
        assert settled[check_id] == pytest.approx(default + CALIBRATION_LIMIT)
    else:
        assert settled[check_id] == pytest.approx(default)


def test_confirms_decay_back_toward_the_family_default() -> None:
    events = [CalibrationEvent("identity", "loosen")] * 5
    events += [CalibrationEvent("identity", "confirm")] * 5
    result = calibrated_thresholds(DEFAULTS, events)
    assert result["identity"] == pytest.approx(DEFAULTS["identity"])


def test_unknown_check_events_are_ignored() -> None:
    result = calibrated_thresholds(DEFAULTS, [CalibrationEvent("unknown", "loosen")] * 3)
    assert result == DEFAULTS


# --- event extraction from stored feedback --------------------------------------


def _verdict(classification: VerdictClassification, checks: JsonValue) -> VerdictRecord:
    return VerdictRecord("v1", "t1", classification, {"checks": checks}, "")


def _feedback(action: FeedbackAction) -> FeedbackRecord:
    return FeedbackRecord("f1", "v1", action, "", "2026-07-06T00:00:00Z")


def test_override_accept_loosens_only_the_failing_checks() -> None:
    checks: JsonValue = [
        {"check_id": "identity", "failing_spans": [[2, 8]]},
        {"check_id": "color", "failing_spans": []},
    ]
    events = events_from_history([(_feedback("accept"), _verdict("repairable", checks))])
    assert events == (CalibrationEvent("identity", "loosen"),)


def test_plain_accept_confirms_every_scored_check() -> None:
    checks: JsonValue = [
        {"check_id": "identity", "failing_spans": []},
        {"check_id": "appearance", "failing_spans": []},
    ]
    events = events_from_history([(_feedback("accept"), _verdict("pass", checks))])
    assert events == (
        CalibrationEvent("identity", "confirm"),
        CalibrationEvent("appearance", "confirm"),
    )


def test_reject_of_a_passing_take_tightens() -> None:
    checks: JsonValue = [{"check_id": "identity", "failing_spans": []}]
    events = events_from_history([(_feedback("reject"), _verdict("pass", checks))])
    assert events == (CalibrationEvent("identity", "tighten"),)


def test_verdicts_without_check_payloads_carry_no_signal() -> None:
    budget_verdict = VerdictRecord("v1", "t1", "fail", {"budget": {"attempts": 3}}, "")
    assert events_from_history([(_feedback("accept"), budget_verdict)]) == ()
