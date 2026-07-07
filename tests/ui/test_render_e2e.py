"""Acceptance 3: render from the UI — enqueue → SSE progress events → verdict.

Runs on the fake backend with the REAL worker thread (started by the app
lifespan); events are read from the actual SSE HTTP stream. The stream is
opened after the batch completes — the bus replays retained events to late
subscribers, and a bounded stream (``?max=``) is the only kind Starlette's
buffering TestClient can finish reading.
"""

import json
import time
from pathlib import Path

from fastapi.testclient import TestClient
from pydantic import JsonValue

from raccord.ui.server import create_app
from tests.ui.conftest import make_facade, seed_renderable_project

_DEADLINE_SECONDS = 30.0


def _wait_for_classification(client: TestClient, shot_id: str) -> dict[str, JsonValue]:
    deadline = time.monotonic() + _DEADLINE_SECONDS
    while time.monotonic() < deadline:
        rows = client.get("/api/shots").json()["shots"]
        row = next(row for row in rows if row["shot_id"] == shot_id)
        if row["classification"] != "unrendered":
            return dict(row)
        time.sleep(0.05)
    raise AssertionError(f"worker produced no verdict for {shot_id} in {_DEADLINE_SECONDS}s")


def test_render_from_ui_end_to_end(ui_project: Path) -> None:
    shot_id = seed_renderable_project(ui_project)
    app = create_app(ui_project, make_facade(ui_project), project_id="p")

    with TestClient(app) as client:  # lifespan starts the worker thread
        response = client.post(f"/api/shots/{shot_id}/render")
        assert response.status_code == 200
        enqueued = response.json()
        assert enqueued["shot_id"] == shot_id
        assert isinstance(enqueued["verify_job_id"], str)

        row = _wait_for_classification(client, shot_id)
        assert row["classification"] == "pass"

        # the SSE stream carries the worker's progress events, in order
        events: list[dict[str, JsonValue]] = []
        with client.stream("GET", "/api/events?max=4") as stream:
            for line in stream.iter_lines():
                if line.startswith("data:"):
                    events.append(json.loads(line.removeprefix("data:")))
        types = [event["type"] for event in events]
        assert types == ["enqueued", "generate", "verify", "batch_done"]
        verify = events[2]
        assert verify["shot_id"] == shot_id
        assert verify["classification"] == "pass"
        assert events[1]["attempt"] == 1

        # the verdict is now visible through the read API
        take_id = verify["take_id"]
        assert isinstance(take_id, str)
        take = client.get(f"/api/takes/{take_id}").json()
        assert take["latest_classification"] == "pass"
        assert take["shot_id"] == shot_id


def test_render_unknown_shot_is_404(ui_project: Path) -> None:
    seed_renderable_project(ui_project)
    app = create_app(ui_project, make_facade(ui_project), project_id="p")
    client = TestClient(app)  # no lifespan: worker not needed for the refusal
    assert client.post("/api/shots/nope/render").status_code == 404
