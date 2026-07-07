"""Rebuilding a lint Verdict from its stored form (M9: UI-triggered repair)."""

import math

import numpy as np

from raccord.lint.models import CheckResult, Verdict
from raccord.lint.verdict import persist_verdict, verdict_from_record
from raccord.world.store import WorldStore
from tests.world.fakes import character_descriptor


def _stored_take(store: WorldStore) -> str:
    entity = store.create_entity("Elena", character_descriptor())
    shot_id = store.add_shot("1.1", [entity], "close")
    return store.record_take(shot_id, {"attempt": 1}, b"video")


def test_roundtrip_preserves_what_repair_planning_needs(store: WorldStore) -> None:
    take_id = _stored_take(store)
    verdict = Verdict(
        classification="repairable",
        per_check=(
            CheckResult(
                check_id="identity",
                subject_id="e1/s1",
                per_frame=np.array([1.0, np.nan, 0.2, 0.1], dtype=np.float32),
                score=0.4,
                failing_spans=((2, 4),),
                diagnosis="identity drift",
            ),
            CheckResult(
                check_id="color",
                subject_id="e2/s2",
                per_frame=np.array([0.9, 0.9], dtype=np.float32),
                score=0.9,
                failing_spans=(),
                diagnosis="",
            ),
        ),
        unchecked=("style:e3/s3",),
        diagnosis="identity drift",
    )
    verdict_id = persist_verdict(store, take_id, verdict)
    record = next(v for v in store.verdicts_for_take(take_id) if v.verdict_id == verdict_id)

    rebuilt = verdict_from_record(record)
    assert rebuilt.classification == "repairable"
    assert rebuilt.diagnosis == "identity drift"
    assert rebuilt.unchecked == ("style:e3/s3",)
    identity, color = rebuilt.per_check
    assert identity.check_id == "identity"
    assert identity.subject_id == "e1/s1"
    assert identity.failing_spans == ((2, 4),)
    assert identity.score == 0.4
    assert identity.per_frame.shape == (4,)
    assert math.isnan(float(identity.per_frame[1]))  # None frame → NaN
    assert float(identity.per_frame[3]) == np.float32(0.1)
    assert color.failing_spans == ()


def test_rebuild_tolerates_score_only_verdicts(store: WorldStore) -> None:
    take_id = _stored_take(store)
    verdict_id = store.record_verdict(take_id, "fail", {"budget": {"attempts": 3}}, "needs_human:")
    record = next(v for v in store.verdicts_for_take(take_id) if v.verdict_id == verdict_id)
    rebuilt = verdict_from_record(record)
    assert rebuilt.classification == "fail"
    assert rebuilt.per_check == ()
    assert rebuilt.unchecked == ()
