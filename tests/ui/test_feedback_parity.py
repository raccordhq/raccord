"""Acceptance 2: API accept/override IS the M5 CLI path (shared, asserted)."""

from pathlib import Path

from fastapi.testclient import TestClient
from typer.testing import CliRunner

import raccord.api as api_module
import raccord.cli.app as cli_module
import raccord.report.feedback as feedback_module
import raccord.ui.server as server_module
from raccord.compile.calibration import project_thresholds
from raccord.compile.defaults import load_family_defaults
from raccord.ui.server import create_app
from raccord.world.store import WorldStore
from tests.ui.conftest import make_facade, seed_fixture_project


def test_cli_and_ui_share_the_facade_feedback_functions() -> None:
    """Not just equal behavior: one door (M10), one implementation (M5).

    The CLI and the daemon both hold THE api module, and the api's
    accept/override delegate to the same report-layer functions.
    """
    assert cli_module.api is api_module  # type: ignore[attr-defined]
    assert server_module.api is api_module  # type: ignore[attr-defined]
    assert api_module._accept_take is feedback_module.accept_take  # type: ignore[attr-defined]
    assert api_module._override_take is feedback_module.override_take  # type: ignore[attr-defined]


def _feedback_rows(root: Path) -> list[tuple[str, str]]:
    with WorldStore(root) as store:
        return [(feedback.action, feedback.note) for feedback, _ in store.feedback_history()]


def _thresholds(root: Path) -> dict[str, float]:
    defaults = load_family_defaults("fake").thresholds
    with WorldStore(root) as store:
        return project_thresholds(defaults, store)


def test_api_override_nudges_thresholds_exactly_like_the_cli(tmp_path: Path) -> None:
    cli_root = tmp_path / "via-cli"
    api_root = tmp_path / "via-api"
    cli_root.mkdir()
    api_root.mkdir()
    cli_ids = seed_fixture_project(cli_root)
    api_ids = seed_fixture_project(api_root)

    # accept-then-override: a confirm AFTER the loosen would decay it back
    runner = CliRunner()
    result = runner.invoke(
        cli_module.app, ["take", "accept", cli_ids["take_pass"], "-p", str(cli_root)]
    )
    assert result.exit_code == 0, result.output
    result = runner.invoke(
        cli_module.app,
        ["take", "override", cli_ids["take_bad"], "--reason", "good enough", "-p", str(cli_root)],
    )
    assert result.exit_code == 0, result.output

    client = TestClient(create_app(api_root, make_facade(api_root), project_id="p"))
    assert client.post(f"/api/takes/{api_ids['take_pass']}/accept", json={}).status_code == 200
    assert (
        client.post(
            f"/api/takes/{api_ids['take_bad']}/override", json={"reason": "good enough"}
        ).status_code
        == 200
    )

    assert _feedback_rows(api_root) == _feedback_rows(cli_root)
    cli_thresholds = _thresholds(cli_root)
    assert _thresholds(api_root) == cli_thresholds
    # and the nudge really happened: the override loosened identity by one step
    defaults = load_family_defaults("fake").thresholds
    assert cli_thresholds["identity"] == defaults["identity"] - 0.02
