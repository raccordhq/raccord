"""SemanticJudgeCheck + rationed fusion (M7 acceptance 4).

The judge ARBITRATES, never gates alone: it may flip an undecidable
obligation to pass/fail, but a pass that depends on judge answers is capped
at pass_with_warnings, and every consultation lands in verdict provenance.
"""

from dataclasses import dataclass, field

import numpy as np
from pydantic import JsonValue

from raccord.core.storypos import StoryPos
from raccord.lint.judge import SemanticJudgeCheck
from raccord.lint.models import CheckResult, JudgeDecision, Verdict
from raccord.lint.verdict import VerdictConfig, VerdictEngine, persist_verdict
from raccord.world.store import WorldStore
from tests.lint.fakes import FakeJudge
from tests.lint.fixtures import solid_frame

TOTAL = 32

CONDITION = "blade visibly notched"

FRAMES = [solid_frame((90, 90, 90)) for _ in range(TOTAL)]


@dataclass(frozen=True)
class _Obligation:
    check_id: str
    subject_id: str
    threshold: float
    params: dict[str, JsonValue] = field(default_factory=dict)
    subject_kind: str = "entity_state"
    semantic: bool = False


@dataclass(frozen=True)
class _Contract:
    obligations: tuple[_Obligation, ...]
    shot_id: str = "shot-1"
    story_pos: StoryPos = StoryPos.parse("4.2")


def _result(check_id: str, subject_id: str, score: float) -> CheckResult:
    return CheckResult(
        check_id=check_id,
        subject_id=subject_id,
        per_frame=np.full(TOTAL, score, dtype=np.float32),
        score=score,
        failing_spans=(),
        diagnosis=f"{check_id} at {score:.2f}",
    )


SEMANTIC = _Obligation(
    check_id="semantic",
    subject_id="4:r-abc",
    subject_kind="scene",
    threshold=0.5,
    params={"condition": CONDITION, "label": "sword"},
    semantic=True,
)
IDENTITY = _Obligation(
    check_id="identity",
    subject_id="e1/s1",
    threshold=0.62,
    params={"entity": "Elena", "state": "default"},
)


def _fuse(
    contract: _Contract,
    results: list[CheckResult],
    judge: FakeJudge,
    *,
    max_calls: int = 4,
    dead_band: float = 0.0,
) -> Verdict:
    engine = VerdictEngine(VerdictConfig(judge_dead_band=dead_band))
    arbitrator = SemanticJudgeCheck(judge, FRAMES, max_calls=max_calls)
    return engine.fuse(results, contract, arbitrator=arbitrator)


# -- semantic obligations (invocation rule a) ---------------------------------


def test_semantic_obligation_answered_from_fixture_caps_at_warnings() -> None:
    judge = FakeJudge({CONDITION: "yes"})
    contract = _Contract((IDENTITY, SEMANTIC))
    verdict = _fuse(contract, [_result("identity", "e1/s1", 0.9)], judge)

    # the judge flipped the semantic obligation to pass, but a verdict that
    # depends on judge answers alone never earns a clean pass
    assert verdict.classification == "pass_with_warnings"
    assert verdict.undecided == ()
    (decision,) = verdict.judge
    assert decision.answer == "pass"
    assert decision.obligation == "semantic:4:r-abc"
    assert CONDITION in decision.question
    assert decision.model_id == "fake-vlm-judge-v1"
    assert "judge" in verdict.diagnosis


def test_semantic_obligation_judge_fail_fails_the_take() -> None:
    judge = FakeJudge({CONDITION: "no"})
    contract = _Contract((IDENTITY, SEMANTIC))
    verdict = _fuse(contract, [_result("identity", "e1/s1", 0.9)], judge)

    assert verdict.classification == "fail"
    assert verdict.judge[0].answer == "fail"


def test_semantic_obligation_without_arbitrator_stays_undecided() -> None:
    contract = _Contract((IDENTITY, SEMANTIC))
    verdict = VerdictEngine().fuse([_result("identity", "e1/s1", 0.9)], contract)

    assert verdict.classification == "pass_with_warnings"
    assert verdict.undecided == ("semantic:4:r-abc",)
    assert verdict.judge == ()


# -- dead-band undecidability (invocation rule b) --------------------------------


def test_dead_band_score_triggers_judge_arbitration() -> None:
    judge = FakeJudge({"Elena": "yes"})
    contract = _Contract((IDENTITY,))
    # 0.60 sits inside the ±0.05 dead-band around the 0.62 threshold
    verdict = _fuse(contract, [_result("identity", "e1/s1", 0.60)], judge, dead_band=0.05)

    assert verdict.classification == "pass_with_warnings"
    assert len(judge.asked) == 1
    (decision,) = verdict.judge
    assert decision.answer == "pass"


def test_clear_scores_never_consult_the_judge() -> None:
    judge = FakeJudge({"Elena": "yes"})
    contract = _Contract((IDENTITY,))

    clear_fail = _fuse(contract, [_result("identity", "e1/s1", 0.5)], judge, dead_band=0.05)
    assert clear_fail.classification == "fail"  # score-only fault, no spans: not repairable

    clear_pass = _fuse(contract, [_result("identity", "e1/s1", 0.9)], judge, dead_band=0.05)
    assert clear_pass.classification == "pass"
    assert clear_pass.judge == ()
    assert judge.asked == []


def test_dead_band_zero_keeps_legacy_behavior() -> None:
    judge = FakeJudge({})
    contract = _Contract((IDENTITY,))
    verdict = _fuse(contract, [_result("identity", "e1/s1", 0.60)], judge)

    assert verdict.classification == "fail"
    assert judge.asked == []


def test_dead_band_without_arbitrator_surfaces_undecided() -> None:
    contract = _Contract((IDENTITY,))
    engine = VerdictEngine(VerdictConfig(judge_dead_band=0.05))
    verdict = engine.fuse([_result("identity", "e1/s1", 0.60)], contract)

    assert verdict.classification == "pass_with_warnings"
    assert verdict.undecided == ("identity:e1/s1",)
    assert "undecidable" in verdict.diagnosis


# -- rationing -----------------------------------------------------------------


def test_call_cap_leaves_excess_questions_undecidable() -> None:
    other = _Obligation(
        check_id="semantic",
        subject_id="4:r-def",
        subject_kind="scene",
        threshold=0.5,
        params={"condition": "cloak still muddy"},
        semantic=True,
    )
    judge = FakeJudge({CONDITION: "yes", "cloak still muddy": "yes"})
    contract = _Contract((SEMANTIC, other))
    verdict = _fuse(contract, [], judge, max_calls=1)

    assert len(judge.asked) == 1  # the N+1th question never reaches the model
    assert verdict.classification == "pass_with_warnings"
    assert verdict.undecided == ("semantic:4:r-def",)
    answers = [decision.answer for decision in verdict.judge]
    assert answers == ["pass", "undecidable"]  # the cap hit is provenance too


def test_schema_violation_retries_once_then_undecidable() -> None:
    # one garbage payload: the retry lands the valid answer
    retried = FakeJudge({CONDITION: "yes"}, garbage_first=1)
    verdict = _fuse(_Contract((SEMANTIC,)), [], retried)
    assert verdict.judge[0].answer == "pass"
    assert len(retried.asked) == 2

    # garbage twice: one retry only, then undecidable
    hopeless = FakeJudge({CONDITION: "yes"}, garbage_first=2)
    verdict = _fuse(_Contract((SEMANTIC,)), [], hopeless)
    assert verdict.judge[0].answer == "undecidable"
    assert verdict.undecided == ("semantic:4:r-abc",)
    assert len(hopeless.asked) == 2


def test_unsure_answer_stays_undecidable() -> None:
    judge = FakeJudge({})  # every question answers "unsure"
    verdict = _fuse(_Contract((SEMANTIC,)), [], judge)
    assert verdict.classification == "pass_with_warnings"
    assert verdict.undecided == ("semantic:4:r-abc",)


# -- provenance persistence ----------------------------------------------------


def test_persist_verdict_records_judge_and_undecided(store: WorldStore) -> None:
    from tests.lint.worldbuild import add_character

    elena_id, _ = add_character(store, "Elena", "elena")
    shot_id = store.add_shot("4.2", [elena_id], "medium")
    take_id = store.record_take(shot_id, {"attempt": 1}, b"video")

    verdict = Verdict(
        classification="pass_with_warnings",
        per_check=(_result("identity", "e1/s1", 0.9),),
        unchecked=(),
        diagnosis="judge-arbitrated",
        undecided=("semantic:4:r-def",),
        judge=(
            JudgeDecision(
                obligation="semantic:4:r-abc",
                question=f'Is this visibly true: "{CONDITION}"?',
                answer="pass",
                model_id="fake-vlm-judge-v1",
            ),
        ),
    )
    persist_verdict(store, take_id, verdict)
    (record,) = store.verdicts_for_take(take_id)
    assert record.scores["undecided"] == ["semantic:4:r-def"]
    judge_rows = record.scores["judge"]
    assert isinstance(judge_rows, list)
    (row,) = judge_rows
    assert isinstance(row, dict)
    assert row["obligation"] == "semantic:4:r-abc"
    assert row["answer"] == "pass"
    assert row["model_id"] == "fake-vlm-judge-v1"
