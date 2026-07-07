"""Shared accept/override actions (M9): the ONE code path CLI and UI use."""

import pytest
from pydantic import JsonValue

from raccord.core.errors import RaccordError
from raccord.report.feedback import accept_take, override_take
from raccord.world.store import WorldStore
from tests.world.fakes import character_descriptor


def _verdicted_take(store: WorldStore, classification: str) -> str:
    entity = store.create_entity("Elena", character_descriptor())
    shot_id = store.add_shot("1.1", [entity], "close")
    manifest: dict[str, JsonValue] = {"attempt": 1}
    take_id = store.record_take(shot_id, manifest, b"video")
    store.record_verdict(take_id, classification, {}, "")  # type: ignore[arg-type]
    return take_id


def test_accept_records_feedback_against_latest_verdict(store: WorldStore) -> None:
    take_id = _verdicted_take(store, "pass")
    stale = store.verdicts_for_take(take_id)[-1]
    fresh_id = store.record_verdict(take_id, "pass_with_warnings", {}, "wobble")

    verdict = accept_take(store, take_id, "looks right")
    assert verdict.verdict_id == fresh_id  # the LATEST verdict, not the first
    (feedback,) = store.feedback_for_verdict(fresh_id)
    assert feedback.action == "accept"
    assert feedback.note == "looks right"
    assert not store.feedback_for_verdict(stale.verdict_id)


def test_override_prefixes_reason_like_the_m5_cli_path(store: WorldStore) -> None:
    take_id = _verdicted_take(store, "fail")
    verdict = override_take(store, take_id, "close enough for the trailer")
    (feedback,) = store.feedback_for_verdict(verdict.verdict_id)
    assert feedback.action == "accept"
    assert feedback.note == "override: close enough for the trailer"


def test_actions_refuse_takes_without_a_verdict(store: WorldStore) -> None:
    entity = store.create_entity("Elena", character_descriptor())
    shot_id = store.add_shot("1.1", [entity], "close")
    take_id = store.record_take(shot_id, {}, b"video")
    with pytest.raises(RaccordError, match="no verdict"):
        accept_take(store, take_id, "")
    with pytest.raises(RaccordError, match="no verdict"):
        override_take(store, take_id, "why")
