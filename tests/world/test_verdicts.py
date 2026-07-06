"""Verdict rows, human feedback (calibration data), sibling passing-take queries."""

import pytest
from pydantic import JsonValue

from raccord.core.errors import NotFoundError, RaccordError
from raccord.world.store import WorldStore
from tests.world.fakes import character_descriptor

SCORES: dict[str, JsonValue] = {
    "identity": {"score": 0.71, "curve": [0.7, 0.72, 0.71]},
    "color": {"score": 0.9, "mean_features": [0.1, 0.2]},
}


def _entity(store: WorldStore) -> str:
    return store.create_entity("Elena", character_descriptor())


def _take(store: WorldStore, entity_id: str, pos: str, tag: str) -> tuple[str, str]:
    shot_id = store.add_shot(pos, [entity_id], "medium")
    take_id = store.record_take(shot_id, {"seed": 1}, f"video-{tag}".encode())
    return shot_id, take_id


def test_record_verdict_round_trips(store: WorldStore) -> None:
    entity = _entity(store)
    _, take_id = _take(store, entity, "4.1", "a")
    verdict_id = store.record_verdict(take_id, "repairable", SCORES, "identity drift from 47")

    verdicts = store.verdicts_for_take(take_id)
    assert [v.verdict_id for v in verdicts] == [verdict_id]
    verdict = verdicts[0]
    assert verdict.take_id == take_id
    assert verdict.classification == "repairable"
    assert verdict.scores == SCORES
    assert verdict.diagnosis == "identity drift from 47"


def test_verdicts_append_in_order_and_are_immutable(store: WorldStore) -> None:
    entity = _entity(store)
    _, take_id = _take(store, entity, "4.1", "a")
    first = store.record_verdict(take_id, "fail", {}, "before repair")
    second = store.record_verdict(take_id, "pass", {}, "after repair")
    assert [v.verdict_id for v in store.verdicts_for_take(take_id)] == [first, second]
    # no mutation API exists for verdicts (I3 discipline)
    public = {n for n in dir(WorldStore) if not n.startswith("_")}
    assert not any(
        n.startswith(("update_verdict", "delete_verdict", "remove_verdict")) for n in public
    )


def test_record_verdict_validates_inputs(store: WorldStore) -> None:
    with pytest.raises(NotFoundError):
        store.record_verdict("missing", "pass", {}, "")
    entity = _entity(store)
    _, take_id = _take(store, entity, "4.1", "a")
    with pytest.raises(RaccordError, match="classification"):
        store.record_verdict(take_id, "maybe", {}, "")  # type: ignore[arg-type]
    with pytest.raises(NotFoundError):
        store.verdicts_for_take("missing")


def test_feedback_round_trips(store: WorldStore) -> None:
    entity = _entity(store)
    _, take_id = _take(store, entity, "4.1", "a")
    verdict_id = store.record_verdict(take_id, "pass_with_warnings", {}, "wobble")
    feedback_id = store.record_verdict_feedback(verdict_id, "accept", "looks fine to me")

    feedback = store.feedback_for_verdict(verdict_id)
    assert [f.feedback_id for f in feedback] == [feedback_id]
    assert feedback[0].verdict_id == verdict_id
    assert feedback[0].action == "accept"
    assert feedback[0].note == "looks fine to me"
    assert feedback[0].wallclock  # provenance timestamp recorded


def test_feedback_validates_inputs(store: WorldStore) -> None:
    entity = _entity(store)
    _, take_id = _take(store, entity, "4.1", "a")
    verdict_id = store.record_verdict(take_id, "pass", {}, "")
    with pytest.raises(NotFoundError):
        store.record_verdict_feedback("missing", "accept")
    with pytest.raises(RaccordError, match="action"):
        store.record_verdict_feedback(verdict_id, "shrug")  # type: ignore[arg-type]
    with pytest.raises(NotFoundError):
        store.feedback_for_verdict("missing")


def test_passing_scene_verdicts_uses_latest_verdict_per_take(store: WorldStore) -> None:
    entity = _entity(store)
    _, take_pass = _take(store, entity, "4.1", "a")
    store.record_verdict(take_pass, "pass", {"tag": "sibling-a"}, "")
    _, take_fail = _take(store, entity, "4.2", "b")
    store.record_verdict(take_fail, "fail", {}, "")
    _, take_repaired = _take(store, entity, "4.3", "c")
    store.record_verdict(take_repaired, "fail", {}, "pre-repair")
    store.record_verdict(take_repaired, "pass", {"tag": "sibling-c"}, "post-repair")
    _, take_regressed = _take(store, entity, "4.4", "d")
    store.record_verdict(take_regressed, "pass", {}, "")
    store.record_verdict(take_regressed, "fail", {}, "re-verified against new canon")
    _, other_scene = _take(store, entity, "5.1", "e")
    store.record_verdict(other_scene, "pass", {}, "")

    verdicts = store.passing_scene_verdicts(scene=4)
    assert [v.take_id for v in verdicts] == [take_pass, take_repaired]
    assert [v.scores["tag"] for v in verdicts] == ["sibling-a", "sibling-c"]


def test_passing_scene_verdicts_excludes_the_shot_under_test(store: WorldStore) -> None:
    entity = _entity(store)
    shot_a, take_a = _take(store, entity, "4.1", "a")
    store.record_verdict(take_a, "pass", {}, "")
    _, take_b = _take(store, entity, "4.2", "b")
    store.record_verdict(take_b, "pass", {}, "")

    verdicts = store.passing_scene_verdicts(scene=4, exclude_shot_id=shot_a)
    assert [v.take_id for v in verdicts] == [take_b]
    assert store.passing_scene_verdicts(scene=9) == ()


def test_feedback_history_joins_verdicts_oldest_first(store: WorldStore) -> None:
    """M5 calibration input: the full accept/override history, in human order."""
    entity = _entity(store)
    _, take_a = _take(store, entity, "4.1", "a")
    _, take_b = _take(store, entity, "4.2", "b")
    verdict_a = store.record_verdict(take_a, "repairable", SCORES, "drift")
    verdict_b = store.record_verdict(take_b, "pass", {}, "clean")
    store.record_verdict_feedback(verdict_b, "accept", "")
    store.record_verdict_feedback(verdict_a, "accept", "override: looked fine")

    history = store.feedback_history()
    assert [(f.verdict_id, v.classification) for f, v in history] == [
        (verdict_b, "pass"),
        (verdict_a, "repairable"),
    ]
    assert history[1][0].note == "override: looked fine"
    assert history[1][1].scores == SCORES
    assert store.feedback_history() == history  # deterministic replay
