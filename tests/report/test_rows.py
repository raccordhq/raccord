"""Dashboard read models: worst-first rollup and per-character drift trends."""

from pydantic import JsonValue

from raccord.report.rows import drift_trends, shot_rows
from raccord.world.store import WorldStore
from tests.world.fakes import character_descriptor


def _identity_scores(entity_id: str, state_id: str, score: float) -> dict[str, JsonValue]:
    return {
        "checks": [
            {
                "check_id": "identity",
                "subject_id": f"{entity_id}/{state_id}",
                "score": score,
                "curve": [score, score],
                "failing_spans": [],
                "diagnosis": "",
            }
        ]
    }


def _take(
    store: WorldStore,
    entity: str,
    pos: str,
    classification: str,
    scores: dict[str, JsonValue] | None = None,
    diagnosis: str = "",
) -> tuple[str, str]:
    shot_id = store.add_shot(pos, [entity], "close")
    manifest: dict[str, JsonValue] = {"attempt": 1, "gpu_seconds": 30.0}
    take_id = store.record_take(shot_id, manifest, f"video-{pos}".encode())
    store.record_verdict(take_id, classification, scores or {}, diagnosis)  # type: ignore[arg-type]
    return shot_id, take_id


def test_shot_rows_worst_first(store: WorldStore) -> None:
    entity = store.create_entity("Elena", character_descriptor())
    passing, _ = _take(store, entity, "1.1", "pass")
    human, _ = _take(store, entity, "1.2", "fail", diagnosis="needs_human: budget spent")
    failed, _ = _take(store, entity, "1.3", "fail")
    repairable, _ = _take(store, entity, "1.4", "repairable")
    unrendered = store.add_shot("1.5", [entity], "close")

    rows = shot_rows(store)
    assert [row.shot_id for row in rows] == [human, failed, repairable, passing, unrendered]
    assert rows[0].needs_human and rows[0].classification == "fail"
    assert rows[-1].classification == "unrendered"


def test_shot_rows_story_order(store: WorldStore) -> None:
    entity = store.create_entity("Elena", character_descriptor())
    late, _ = _take(store, entity, "2.1", "fail")
    early, _ = _take(store, entity, "1.1", "pass")
    rows = shot_rows(store, worst_first=False)
    assert [row.shot_id for row in rows] == [early, late]


def test_shot_rows_accumulate_attempts_and_gpu_minutes(store: WorldStore) -> None:
    entity = store.create_entity("Elena", character_descriptor())
    shot_id = store.add_shot("1.1", [entity], "close")
    for attempt in (1, 2):
        manifest: dict[str, JsonValue] = {"attempt": attempt, "gpu_seconds": 60.0}
        take_id = store.record_take(shot_id, manifest, f"video-{attempt}".encode())
        store.record_verdict(take_id, "repairable" if attempt == 1 else "pass", {})
    (row,) = shot_rows(store)
    assert row.attempts == 2
    assert row.gpu_minutes == 2.0
    assert row.classification == "pass"  # the LATEST take's latest verdict wins


def test_drift_trends_follow_story_order_per_character(store: WorldStore) -> None:
    elena = store.create_entity("Elena", character_descriptor())
    marco = store.create_entity("Marco", character_descriptor(hair_color="#000000"))
    elena_state = store.state_id(elena, "default")
    marco_state = store.state_id(marco, "default")
    # inserted out of story order on purpose
    _take(store, elena, "1.3", "pass", _identity_scores(elena, elena_state, 0.7))
    _take(store, elena, "1.1", "pass", _identity_scores(elena, elena_state, 0.9))
    _take(store, marco, "1.2", "pass", _identity_scores(marco, marco_state, 0.5))
    store.add_shot("1.4", [elena], "close")  # unrendered: no point

    trends = {trend.name: trend for trend in drift_trends(store)}
    assert set(trends) == {"Elena", "Marco"}
    assert [(str(pos), score) for pos, score in trends["Elena"].points] == [
        ("1.1", 0.9),
        ("1.3", 0.7),
    ]
    assert [(str(pos), score) for pos, score in trends["Marco"].points] == [("1.2", 0.5)]
