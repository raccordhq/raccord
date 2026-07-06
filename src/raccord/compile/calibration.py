"""Threshold calibration v1: fold accept/override history into thresholds.

Pure and deterministic (M5): the project's per-check thresholds are a fold
of :class:`CalibrationEvent`s over the family defaults — no calibration
state is ever stored, mirroring the event-sourced world. Every event moves
one check's threshold by at most :data:`CALIBRATION_STEP`, and the result
stays clamped inside family default ± :data:`CALIBRATION_LIMIT` (and
``[0, 1]``), so a burst of enthusiastic overrides can never disable a check.

Event semantics, derived from ``verdicts_feedback`` joined to verdicts:

- ``loosen`` — a human accepted a take the verdict had failed (an
  override): the failing checks judged too strictly, step their thresholds
  down.
- ``tighten`` — a human rejected a take the verdict had passed: the passing
  checks judged too laxly, step their thresholds up.
- ``confirm`` — a plain accept of a passing take: drift back toward the
  family default, one step at a time.

Calibrated thresholds snapshot into every new contract at compile time (the
orchestrator stamps them into the take manifest), so old verdicts stay
interpretable no matter how calibration moves later.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Literal, Protocol

from raccord.world.store import FeedbackRecord, VerdictRecord

CALIBRATION_STEP = 0.02
"""Threshold movement per feedback event (the bounded ±δ)."""

CALIBRATION_LIMIT = 0.1
"""Maximum distance calibration may take a threshold from its family default."""

_FAILING = frozenset({"repairable", "fail"})
_PASSING = frozenset({"pass", "pass_with_warnings"})

Direction = Literal["loosen", "tighten", "confirm"]


@dataclass(frozen=True, slots=True)
class CalibrationEvent:
    """One human signal about one check's threshold."""

    check_id: str
    direction: Direction


def calibrated_thresholds(
    defaults: Mapping[str, float],
    events: Iterable[CalibrationEvent],
    *,
    step: float = CALIBRATION_STEP,
    limit: float = CALIBRATION_LIMIT,
) -> dict[str, float]:
    """Fold feedback events over the family-default thresholds.

    Pure function: same defaults + same event sequence → same thresholds.
    Events for checks without a family default are ignored (there is no
    anchor to clamp around).

    Args:
        defaults: Family-default thresholds by check id.
        events: Feedback events, oldest first.
        step: Movement per event (±δ).
        limit: Clamp radius around each default.
    """
    thresholds = dict(defaults)
    for event in events:
        default = defaults.get(event.check_id)
        if default is None:
            continue
        current = thresholds[event.check_id]
        if event.direction == "loosen":
            moved = current - step
        elif event.direction == "tighten":
            moved = current + step
        else:  # confirm: decay toward the family default, never past it
            gap = default - current
            moved = current + max(-step, min(step, gap))
        clamped = max(default - limit, min(default + limit, moved))
        thresholds[event.check_id] = max(0.0, min(1.0, clamped))
    return thresholds


def events_from_history(
    history: Iterable[tuple[FeedbackRecord, VerdictRecord]],
) -> tuple[CalibrationEvent, ...]:
    """Translate stored feedback rows into calibration events, oldest first.

    An accept against a failing verdict (the CLI's ``take override`` path)
    loosens every check that reported failing spans; a plain accept of a
    passing verdict confirms every scored check; a reject of a passing
    verdict tightens every scored check. Anything else carries no signal.
    """
    events: list[CalibrationEvent] = []
    for feedback, verdict in history:
        raw_checks = verdict.scores.get("checks")
        if not isinstance(raw_checks, list):
            continue
        failing: list[str] = []
        scored: list[str] = []
        for item in raw_checks:
            if not isinstance(item, dict):
                continue
            check_id = item.get("check_id")
            if not isinstance(check_id, str):
                continue
            scored.append(check_id)
            if item.get("failing_spans"):
                failing.append(check_id)
        if feedback.action == "accept" and verdict.classification in _FAILING:
            events.extend(CalibrationEvent(check_id, "loosen") for check_id in failing)
        elif feedback.action == "accept" and verdict.classification in _PASSING:
            events.extend(CalibrationEvent(check_id, "confirm") for check_id in scored)
        elif feedback.action == "reject" and verdict.classification in _PASSING:
            events.extend(CalibrationEvent(check_id, "tighten") for check_id in scored)
    return tuple(events)


class HistorySource(Protocol):
    """Anything that can replay the project's feedback history (the store)."""

    def feedback_history(self) -> tuple[tuple[FeedbackRecord, VerdictRecord], ...]:
        """Feedback rows joined to their verdicts, oldest first."""
        ...


def project_thresholds(defaults: Mapping[str, float], source: HistorySource) -> dict[str, float]:
    """The project's current calibrated thresholds, straight from the store."""
    return calibrated_thresholds(defaults, events_from_history(source.feedback_history()))
