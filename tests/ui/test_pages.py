"""HTML assertions over the served pages (M9 acceptance 5)."""

from pathlib import Path

from fastapi.testclient import TestClient

from raccord.ui.server import create_app
from tests.ui.conftest import make_facade, seed_fixture_project


def _client(root: Path) -> TestClient:
    return TestClient(create_app(root, make_facade(root), project_id="proj-test"))


def test_dashboard_orders_worst_first(ui_project: Path) -> None:
    ids = seed_fixture_project(ui_project)
    client = _client(ui_project)

    html = client.get("/").text
    positions = [
        html.index(f'id="shot-{ids[key]}"')
        for key in ("shot_human", "shot_bad", "shot_pass", "shot_unrendered")
    ]
    assert positions == sorted(positions), "dashboard rows must be worst-first"
    assert "fail (needs human)" in html
    assert "unrendered" in html
    # the drift trend strip for Elena is there, as an inline SVG sparkline
    assert "Elena" in html
    assert '<svg class="spark"' in html


def test_take_room_shades_failing_spans_and_shows_both_panes(ui_project: Path) -> None:
    ids = seed_fixture_project(ui_project)
    client = _client(ui_project)

    html = client.get(f"/takes/{ids['take_bad']}").text
    # the check-curve heatmap strip, with the failing span shaded
    assert '<svg class="heatmap"' in html
    assert '<rect class="failing"' in html
    assert 'class="hm-cell nosignal"' in html  # the None frame in the curve
    # the video element streams the take's blob
    assert "<video controls" in html
    assert "/blobs/" in html
    # both comparison panes: canonical references and adjacent PASSING takes
    assert 'id="canon-pane"' in html
    assert 'id="passing-pane"' in html
    assert f"/blobs/{ids['ref_blob']}" in html  # canon pack image
    assert "1.1" in html  # the adjacent passing shot's story position
    # all four actions
    for action in (">accept<", ">override<", ">re-roll<", ">repair<"):
        assert action in html


def test_take_room_passing_pane_skips_failing_siblings(ui_project: Path) -> None:
    ids = seed_fixture_project(ui_project)
    client = _client(ui_project)
    # 1.4 (needs_human fail): walking outward, 1.2 (repairable) is skipped
    # and 1.1 (pass) is picked; nothing after 1.4 passes
    html = client.get(f"/takes/{ids['take_human']}").text
    assert f"/takes/{ids['take_pass']}" in html
    assert f"/takes/{ids['take_bad']}" not in html


def test_world_browser_page(ui_project: Path) -> None:
    ids = seed_fixture_project(ui_project)
    client = _client(ui_project)

    html = client.get("/world").text
    assert "Elena" in html
    assert "rain-soaked" in html
    assert f"/blobs/{ids['ref_blob']}" in html  # reference pack image
    assert "LightingContinuity" in html  # rule row
    assert "state switch" in html  # timeline entry


def test_contract_preview_page(ui_project: Path) -> None:
    ids = seed_fixture_project(ui_project)
    client = _client(ui_project)

    html = client.get(f"/shots/{ids['shot_pass']}/contract").text
    assert "Continuity contract" in html
    assert "identity" in html
    assert "entity data" in html  # entity-derived provenance
    assert ids["rule"] in html  # the lighting rule's provenance on color

    assert client.get("/shots/nope/contract").status_code == 404
