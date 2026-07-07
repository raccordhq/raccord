"""raccord serve wiring (M9): the CLI-built daemon app over a real project."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from raccord.cli.app import _daemon_app, app
from raccord.core.config import load_config
from raccord.core.errors import RaccordError

runner = CliRunner()


@pytest.fixture()
def project(tmp_path: Path) -> Path:
    root = tmp_path / "movie"
    result = runner.invoke(app, ["init", str(root)])
    assert result.exit_code == 0, result.output
    return root


def test_daemon_app_serves_the_initialized_project(project: Path) -> None:
    daemon = _daemon_app(project, "fake")
    client = TestClient(daemon)

    summary = client.get("/api/project").json()
    assert summary["project_id"] == load_config(project).project_id
    assert summary["family"] == "fake"
    assert summary["shots"] == 0

    assert client.get("/").status_code == 200  # dashboard renders on empty projects
    assert client.get("/world").status_code == 200


def test_daemon_app_refuses_unwired_backends(project: Path) -> None:
    with pytest.raises(RaccordError, match="comfyui"):
        _daemon_app(project, "comfyui")
    with pytest.raises(RaccordError, match="unknown backend"):
        _daemon_app(project, "nope")


def test_serve_help_documents_the_no_auth_localhost_default() -> None:
    result = runner.invoke(app, ["serve", "--help"])
    assert result.exit_code == 0
    assert "no auth" in result.output.lower()
