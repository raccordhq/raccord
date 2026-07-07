"""API contract tests over the fixture project (M9 acceptance 1)."""

from pathlib import Path

from fastapi.testclient import TestClient

from raccord.ui.server import create_app
from raccord.world.store import WorldStore
from tests.ui.conftest import (
    FAILING_SPANS,
    IDENTITY_CURVE,
    make_facade,
    seed_fixture_project,
)


def _client(root: Path) -> TestClient:
    return TestClient(create_app(root, make_facade(root), project_id="proj-test"))


def test_shots_order_worst_first_by_default(ui_project: Path) -> None:
    ids = seed_fixture_project(ui_project)
    client = _client(ui_project)

    payload = client.get("/api/shots").json()
    ordered = [row["shot_id"] for row in payload["shots"]]
    assert ordered == [
        ids["shot_human"],
        ids["shot_bad"],
        ids["shot_pass"],
        ids["shot_unrendered"],
    ]
    human = payload["shots"][0]
    assert human["needs_human"] is True
    assert human["classification"] == "fail"
    assert human["gpu_minutes"] == 1.0

    story = client.get("/api/shots", params={"order": "story"}).json()
    assert [row["shot_id"] for row in story["shots"]] == [
        ids["shot_pass"],
        ids["shot_bad"],
        ids["shot_human"],
        ids["shot_unrendered"],
    ]


def test_take_detail_curves_match_stored_verdict(ui_project: Path) -> None:
    ids = seed_fixture_project(ui_project)
    client = _client(ui_project)

    payload = client.get(f"/api/takes/{ids['take_bad']}").json()
    assert payload["shot_id"] == ids["shot_bad"]
    assert payload["story_pos"] == "1.2"
    assert payload["latest_classification"] == "repairable"
    (verdict,) = payload["verdicts"]
    (check,) = verdict["scores"]["checks"]
    assert check["curve"] == IDENTITY_CURVE  # arrays exactly as persisted
    assert check["failing_spans"] == FAILING_SPANS

    with WorldStore(ui_project) as store:
        stored = store.verdicts_for_take(ids["take_bad"])[-1]
    assert verdict["scores"] == stored.scores

    assert client.get("/api/takes/nope").status_code == 404


def test_contract_carries_rule_provenance(ui_project: Path) -> None:
    ids = seed_fixture_project(ui_project)
    client = _client(ui_project)

    payload = client.get(f"/api/contracts/{ids['shot_pass']}").json()
    assert payload["story_pos"] == "1.1"
    assert "Continuity contract" in payload["text"]
    color = next(ob for ob in payload["obligations"] if ob["check_id"] == "color")
    assert color["provenance"] == {"rule_id": ids["rule"], "rule_type": "LightingContinuity"}
    assert ids["rule"] in color["source"]
    identity = next(ob for ob in payload["obligations"] if ob["check_id"] == "identity")
    assert identity["provenance"] is None
    assert identity["source"] == "entity data"

    assert client.get("/api/contracts/nope").status_code == 404


def test_world_browser_data(ui_project: Path) -> None:
    ids = seed_fixture_project(ui_project)
    client = _client(ui_project)

    payload = client.get("/api/world").json()
    (elena,) = payload["entities"]
    assert elena["name"] == "Elena"
    assert [state["name"] for state in elena["states"]] == ["default", "rain-soaked"]
    default_state = elena["states"][0]
    assert default_state["references"][0]["blob_ref"] == ids["ref_blob"]

    (rule,) = payload["rules"]
    assert rule["rule_id"] == ids["rule"]
    assert rule["status"] == "active"
    assert "LightingContinuity" in rule["description"]

    texts = [entry["text"] for entry in payload["timeline"]]
    assert any("rain-soaked" in text for text in texts)  # the 1.3 state switch
    assert any("LightingContinuity" in text for text in texts)


def test_project_summary(ui_project: Path) -> None:
    seed_fixture_project(ui_project)
    client = _client(ui_project)

    payload = client.get("/api/project").json()
    assert payload["project_id"] == "proj-test"
    assert payload["family"] == "fake"
    assert payload["shots"] == 4
    assert payload["takes"] == 3
    assert payload["entities"] == 1


def test_accept_and_override_record_feedback(ui_project: Path) -> None:
    ids = seed_fixture_project(ui_project)
    client = _client(ui_project)

    accepted = client.post(f"/api/takes/{ids['take_pass']}/accept", json={"note": "ship it"})
    assert accepted.status_code == 200
    assert accepted.json()["classification"] == "pass"

    overridden = client.post(
        f"/api/takes/{ids['take_bad']}/override", json={"reason": "good enough"}
    )
    assert overridden.status_code == 200

    take = client.get(f"/api/takes/{ids['take_bad']}").json()
    (verdict,) = take["verdicts"]
    (feedback,) = verdict["feedback"]
    assert feedback["action"] == "accept"
    assert feedback["note"] == "override: good enough"

    # a take with no verdict yet cannot take feedback (409, not a 500)
    with WorldStore(ui_project) as store:
        bare = store.record_take(ids["shot_unrendered"], {"attempt": 1}, b"bare")
    assert client.post(f"/api/takes/{bare}/accept", json={}).status_code == 409
    assert client.post(f"/api/takes/{bare}/accept", json={}).json()["detail"].startswith("take")
