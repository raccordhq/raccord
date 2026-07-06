"""M6 CLI: rule add/list/retire, the continuity timeline, plan --explain."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from raccord.cli.app import app
from tests.world.fakes import character_descriptor, prop_descriptor, style_descriptor

runner = CliRunner()


def _run(*args: str) -> str:
    result = runner.invoke(app, list(args))
    assert result.exit_code == 0, f"{args}: {result.output}"
    return result.output.strip()


def _fail(*args: str) -> str:
    result = runner.invoke(app, list(args))
    assert result.exit_code != 0, f"{args} unexpectedly succeeded: {result.output}"
    return result.output


@pytest.fixture()
def project(tmp_path: Path) -> Path:
    root = tmp_path / "movie"
    _run("init", str(root))
    p = str(root)
    character = character_descriptor().model_dump_json()
    _run("entity", "add", "Elena", "--kind", "character", "--descriptor", character, "-p", p)
    _run("entity", "add", "Marco", "--kind", "character", "--descriptor", character, "-p", p)
    prop = prop_descriptor().model_dump_json()
    _run("entity", "add", "Dagger", "--kind", "prop", "--descriptor", prop, "-p", p)
    return root


def test_rule_add_list_retire_round_trip(project: Path) -> None:
    p = str(project)
    rule_id = _run(
        "rule",
        "add",
        "prop-custody",
        "--prop",
        "Dagger",
        "--holder",
        "Elena",
        "--from",
        "4.1",
        "--to",
        "4.5",
        "-p",
        p,
    )
    assert rule_id.startswith("r-")

    listing = _run("rule", "list", "-p", p)
    assert rule_id in listing
    assert "PropCustody" in listing
    assert "Dagger" in listing
    assert "Elena" in listing
    assert "active" in listing

    _run("rule", "retire", rule_id, "--at", "4.4", "-p", p)
    listing = _run("rule", "list", "-p", p)
    assert "retired at 4.4" in listing

    assert "error:" in _fail("rule", "retire", rule_id, "-p", p)  # already retired


def test_rule_add_axis_variants(project: Path) -> None:
    p = str(project)
    declared = _run(
        "rule",
        "add",
        "axis-of-action",
        "--scene",
        "4",
        "--between",
        "Elena,Marco",
        "-p",
        p,
    )
    established = _run("rule", "add", "axis-of-action", "--scene", "5", "--established", "-p", p)
    assert declared != established
    listing = _run("rule", "list", "-p", p)
    assert "line Elena-Marco" in listing
    assert "established by first pass" in listing


def test_rule_add_lighting_and_style_lock(project: Path) -> None:
    p = str(project)
    style = style_descriptor().model_dump_json()
    _run("entity", "add", "Noir", "--kind", "style", "--descriptor", style, "-p", p)
    _run("rule", "add", "lighting", "--scene", "4", "--profile", "strict", "-p", p)
    _run(
        "rule",
        "add",
        "style-lock",
        "--style",
        "Noir",
        "--scope",
        "scene",
        "--scene",
        "4",
        "-p",
        p,
    )
    listing = _run("rule", "list", "-p", p)
    assert "LightingContinuity" in listing
    assert "strict" in listing
    assert "StyleLock" in listing
    assert "Noir" in listing


def test_rule_add_rejects_nonsense(project: Path) -> None:
    p = str(project)
    assert "error:" in _fail("rule", "add", "no-such-type", "-p", p)
    assert "error:" in _fail("rule", "add", "axis-of-action", "-p", p)  # no scene
    assert "error:" in _fail(
        "rule", "add", "axis-of-action", "--scene", "4", "-p", p
    )  # neither --between nor --established
    assert "error:" in _fail(
        "rule",
        "add",
        "prop-custody",
        "--prop",
        "Dagger",
        "--holder",
        "Ghost",
        "--from",
        "4.1",
        "--to",
        "4.5",
        "-p",
        p,
    )  # unknown holder entity


def test_timeline_orders_switches_and_rule_spans(project: Path) -> None:
    p = str(project)
    _run("entity", "state", "add", "Elena", "rain-soaked", "-p", p)
    _run("event", "add", "4.3", "Elena", "rain-soaked", "-p", p)
    custody = _run(
        "rule",
        "add",
        "prop-custody",
        "--prop",
        "Dagger",
        "--holder",
        "Elena",
        "--from",
        "4.1",
        "--to",
        "4.5",
        "-p",
        p,
    )
    _run("rule", "add", "axis-of-action", "--scene", "4", "--between", "Elena,Marco", "-p", p)
    _run("rule", "retire", custody, "--at", "4.6", "-p", p)

    timeline = _run("timeline", "-p", p)
    lines = timeline.splitlines()
    custody_line = next(line for line in lines if "PropCustody" in line)
    switch_line = next(line for line in lines if "rain-soaked" in line)
    retire_line = next(line for line in lines if "retired" in line)
    assert "4.1–4.5" in custody_line
    assert "Dagger with Elena" in custody_line
    assert "Elena -> rain-soaked" in switch_line
    assert custody
    assert custody in retire_line
    assert lines.index(custody_line) < lines.index(switch_line) < lines.index(retire_line)
    axis_line = next(line for line in lines if "AxisOfAction" in line)
    assert "line Elena-Marco" in axis_line

    # scene filter: scene 9 has nothing
    assert "no timeline entries" in _run("timeline", "9", "-p", p)


def test_plan_explain_shows_provenance(project: Path) -> None:
    p = str(project)
    rule_id = _run(
        "rule",
        "add",
        "prop-custody",
        "--prop",
        "Dagger",
        "--holder",
        "Elena",
        "--from",
        "4.1",
        "--to",
        "4.5",
        "-p",
        p,
    )
    _run("rule", "add", "lighting", "--scene", "4", "--profile", "strict", "-p", p)
    _run("shot", "add", "4.2", "--entities", "Elena,Dagger", "--framing", "medium", "-p", p)

    plain = _run("plan", "4.2", "-p", p)
    assert f"from PropCustody {rule_id}" in plain  # contract rendering shows provenance

    explained = _run("plan", "4.2", "--explain", "-p", p)
    assert "provenance:" in explained
    assert f"PropCustody {rule_id}" in explained
    assert "entity data" in explained
    assert "threshold" in explained  # the lighting adjustment is spelled out
