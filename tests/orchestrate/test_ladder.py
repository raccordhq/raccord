"""hardening_for: fault selection, addressability, attribute policy (unit)."""

import numpy as np

from raccord.core.storypos import StoryPos
from raccord.lint.models import CheckResult, Verdict
from raccord.orchestrate.ladder import hardening_for
from tests.compile.fakes import entity_snapshot, snapshot_for
from tests.world.fakes import character_descriptor, location_descriptor

POS = StoryPos(1, 1)

ELENA = entity_snapshot("e1", "Elena", character_descriptor())  # has marks
UNMARKED = entity_snapshot(
    "e2", "Marco", character_descriptor().model_copy(update={"distinguishing_marks": ()})
)
ALLEY = entity_snapshot("e3", "Alley", location_descriptor())

SNAPSHOT = snapshot_for([ELENA, UNMARKED, ALLEY], POS)


def _result(check_id: str, entity_id: str, failing: bool) -> CheckResult:
    return CheckResult(
        check_id=check_id,
        subject_id=f"{entity_id}/{entity_id}-s0",
        per_frame=np.ones(10, dtype=np.float32),
        score=0.3 if failing else 0.99,
        failing_spans=((2, 8),) if failing else (),
        diagnosis="synthetic",
    )


def _verdict(*results: CheckResult) -> Verdict:
    return Verdict(
        classification="repairable", per_check=results, unchecked=(), diagnosis="synthetic"
    )


def test_attempt_two_is_a_plain_reseed() -> None:
    verdict = _verdict(_result("identity", "e1", failing=True))
    assert hardening_for(verdict, SNAPSHOT, next_attempt=2) is None


def test_passing_results_are_skipped_to_find_the_actual_fault() -> None:
    verdict = _verdict(
        _result("identity", "e1", failing=False),  # Elena is fine
        _result("identity", "e2", failing=True),  # Marco drifted
    )
    hardening = hardening_for(verdict, SNAPSHOT, next_attempt=3)
    assert hardening is not None
    assert hardening.entity_id == "e2"
    assert hardening.attribute == "eyes"  # no marks to promote


def test_marked_character_promotes_marks() -> None:
    verdict = _verdict(_result("identity", "e1", failing=True))
    hardening = hardening_for(verdict, SNAPSHOT, next_attempt=3)
    assert hardening is not None
    assert (hardening.entity_id, hardening.attribute) == ("e1", "marks")


def test_color_fault_promotes_the_location_palette() -> None:
    verdict = _verdict(_result("color", "e3", failing=True))
    hardening = hardening_for(verdict, SNAPSHOT, next_attempt=3)
    assert hardening is not None
    assert (hardening.entity_id, hardening.attribute) == ("e3", "palette")


def test_non_ladder_faults_yield_no_hint() -> None:
    verdict = _verdict(_result("style", "e1", failing=True))
    assert hardening_for(verdict, SNAPSHOT, next_attempt=3) is None
