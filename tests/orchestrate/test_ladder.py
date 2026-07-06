"""hardening_for: fault selection, addressability, attribute policy (unit)."""

import numpy as np

from raccord.core.storypos import StoryPos
from raccord.lint.models import CheckResult, Verdict
from raccord.orchestrate.ladder import POOR_TAIL_SCORE, chain_substitution_rank, hardening_for
from tests.compile.fakes import entity_snapshot, snapshot_for
from tests.world.fakes import character_descriptor, location_descriptor, prop_descriptor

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


def test_appearance_fault_promotes_marks_or_prop_distinguishers() -> None:
    """M5: appearance/prop faults promote the entity's most distinguishing attribute."""
    sword = entity_snapshot("e4", "Sword", prop_descriptor())  # has distinguishing
    snapshot = snapshot_for([ELENA, sword], POS)

    hardening = hardening_for(
        _verdict(_result("appearance", "e1", failing=True)), snapshot, next_attempt=3
    )
    assert hardening is not None
    assert (hardening.entity_id, hardening.attribute) == ("e1", "marks")

    hardening = hardening_for(
        _verdict(_result("prop_presence", "e4", failing=True)), snapshot, next_attempt=3
    )
    assert hardening is not None
    assert (hardening.entity_id, hardening.attribute) == ("e4", "distinguishing")


def test_scene_level_custody_fault_reseeds_without_a_hint() -> None:
    """M5: a prop_custody fault (scene subject) is addressable but carries no hint."""
    custody = CheckResult(
        check_id="prop_custody",
        subject_id="4",  # scene subject: no entity/state split
        per_frame=np.ones(10, dtype=np.float32),
        score=0.3,
        failing_spans=((2, 8),),
        diagnosis="synthetic",
    )
    assert hardening_for(_verdict(custody), SNAPSHOT, next_attempt=3) is None


# --- chain-frame substitution decision (M5 ladder step 3) ----------------------


def test_poor_used_frame_yields_the_next_rank() -> None:
    scores = [0.5, 0.9, 0.4, 0.6]  # order: (1, 3, 0, 2)
    assert chain_substitution_rank(scores, used_rank=1) == 2  # used 0.6: poor
    assert chain_substitution_rank(scores, used_rank=2) == 3  # used 0.5: poor


def test_well_scoring_used_frame_is_not_substituted() -> None:
    scores = [0.5, 0.9, 0.4, 0.6]
    assert scores[1] >= POOR_TAIL_SCORE
    assert chain_substitution_rank(scores, used_rank=0) is None  # used the 0.9 frame


def test_exhausted_candidates_yield_none() -> None:
    scores = [0.5, 0.4]
    assert chain_substitution_rank(scores, used_rank=1) is None  # no rank 2
    assert chain_substitution_rank(scores, used_rank=7) is None  # out of range
    assert chain_substitution_rank([], used_rank=0) is None
    assert chain_substitution_rank([0.2], used_rank=0) is None  # poor, but alone
