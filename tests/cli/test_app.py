"""CLI end-to-end: the toy project (acceptance 1) and rerender (acceptance 3)."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from raccord.cli.app import app
from raccord.world.store import WorldStore
from tests.world.fakes import character_descriptor, prop_descriptor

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
    return root


def _toy_project(project: Path, tmp_path: Path) -> dict[str, str]:
    """Acceptance-1 script: 2 characters, 1 prop, 3 shots, one state switch."""
    p = str(project)
    refs = {}
    for name in ("elena", "elena-rain", "marco"):
        path = tmp_path / f"{name}.ref"
        path.write_bytes(f"synthetic-ref-{name}".encode())
        refs[name] = str(path)

    character = character_descriptor().model_dump_json()
    _run("entity", "add", "Elena", "--kind", "character", "--descriptor", character, "-p", p)
    _run("entity", "add", "Marco", "--kind", "character", "--descriptor", character, "-p", p)
    _run(
        "entity",
        "add",
        "Dagger",
        "--kind",
        "prop",
        "--descriptor",
        prop_descriptor().model_dump_json(),
        "-p",
        p,
    )
    _run("entity", "state", "add", "Elena", "rain-soaked", "-p", p)
    _run("entity", "ref", "add", "Elena", "default", refs["elena"], "-p", p)
    _run("entity", "ref", "add", "Elena", "rain-soaked", refs["elena-rain"], "-p", p)
    _run("entity", "ref", "add", "Marco", "default", refs["marco"], "-p", p)
    # the state switch lands between shot 2 (1.2) and shot 3 (1.3)
    _run("event", "add", "1.3", "Elena", "rain-soaked", "-p", p)

    shot_1 = _run("shot", "add", "1.1", "--entities", "Elena", "--framing", "close", "-p", p)
    shot_2 = _run(
        "shot", "add", "1.2", "--entities", "Marco,Dagger", "--framing", "medium", "-p", p
    )
    shot_3 = _run("shot", "add", "1.3", "--entities", "Elena", "--framing", "close", "-p", p)
    return {"1.1": shot_1, "1.2": shot_2, "1.3": shot_3}


def test_toy_project_end_to_end(project: Path, tmp_path: Path) -> None:
    """Acceptance 1: script → render all → verdicts persisted → report."""
    shots = _toy_project(project, tmp_path)
    p = str(project)

    plan_output = _run("plan", "*", "-p", p)
    assert "state=rain-soaked" in plan_output  # shot 3 resolves the switched state
    assert "state=default" in plan_output  # shots 1 and 2 do not
    assert "[identity]" in plan_output

    render_output = _run("render", "*", "--backend", "fake", "-p", p)
    assert "rendered 3, verified 3" in render_output
    assert "needs_human 0" in render_output

    with WorldStore(project) as store:
        for pos, shot_id in shots.items():
            takes = store.takes_for_shot(shot_id)
            assert len(takes) == 1, pos
            (verdict,) = store.verdicts_for_take(takes[0].take_id)
            assert verdict.classification == "pass", (pos, verdict.diagnosis)
        # shot 3 was verified against the rain-soaked canon, not default
        rain_take = store.takes_for_shot(shots["1.3"])[0]
        (rain_verdict,) = store.verdicts_for_take(rain_take.take_id)
        elena_id = store.entity_id("Elena")
        rain_state = store.state_id(elena_id, "rain-soaked")
        checks = rain_verdict.scores["checks"]
        assert isinstance(checks, list)
        identity_subjects = [
            c["subject_id"]
            for c in checks
            if isinstance(c, dict) and c.get("check_id") == "identity"
        ]
        assert identity_subjects == [f"{elena_id}/{rain_state}"]

    report_path = _run("report", "-p", p)
    index = Path(report_path)
    assert index.exists()
    html = index.read_text(encoding="utf-8")
    for shot_id in shots.values():
        assert shot_id in html


def test_rerender_reproduces_bundle_after_unrelated_events(project: Path, tmp_path: Path) -> None:
    """Acceptance 3: identical bundle_hash at the stored world version (I4/I2)."""
    _toy_project(project, tmp_path)
    p = str(project)
    _run("render", "*", "--backend", "fake", "-p", p)

    with WorldStore(project) as store:
        take = store.takes_for_shot(store.list_shots()[0].shot_id)[0]
        original_hash = take.manifest["bundle_hash"]

    # unrelated world evolution AFTER the take: new entity, new state switch
    _run(
        "entity",
        "add",
        "Extra",
        "--kind",
        "character",
        "--descriptor",
        character_descriptor(hair_color="#000000").model_dump_json(),
        "-p",
        p,
    )
    _run("entity", "state", "add", "Extra", "hooded", "-p", p)
    _run("event", "add", "9.1", "Extra", "hooded", "-p", p)

    output = _run("rerender", take.take_id, "-p", p)
    assert f"bundle hash verified ({original_hash})" in output

    with WorldStore(project) as store:
        new_take_id = output.splitlines()[-1].strip()
        new_take = store.take(new_take_id)
        assert new_take.manifest["bundle_hash"] == original_hash
        assert new_take.manifest["rerender_of"] == take.take_id
        # bit-identical output on the same (fake) hardware class
        assert new_take.output_blob == take.output_blob


def test_rerender_refuses_a_tampered_manifest(project: Path, tmp_path: Path) -> None:
    """The I2 guard actually refuses: mismatching bundle_hash, no new take."""
    _toy_project(project, tmp_path)
    p = str(project)
    _run("render", "1.1", "--backend", "fake", "-p", p)

    with WorldStore(project) as store:
        take = store.takes_for_shot(store.list_shots()[0].shot_id)[0]
        tampered_manifest = dict(take.manifest)
        tampered_manifest["bundle_hash"] = "0" * 64
        tampered_id = store.record_take(take.shot_id, tampered_manifest, b"tampered-video")
        takes_before = len(store.takes_for_shot(take.shot_id))

    output = _fail("rerender", tampered_id, "-p", p)
    assert "refusing to submit" in output

    with WorldStore(project) as store:
        assert len(store.takes_for_shot(take.shot_id)) == takes_before  # nothing recorded


def test_orchestrator_wiring_honors_project_config(project: Path) -> None:
    """Configured budgets/device profile reach the scheduler unchanged."""
    from raccord.cli.app import _orchestrator
    from raccord.cli.backends import wire_backend
    from raccord.cli.config import BudgetsConfig, DeviceProfileConfig, ProjectConfig
    from raccord.orchestrate.queue import JobQueue
    from raccord.orchestrate.scheduler import Budgets, DeviceProfile

    config = ProjectConfig(
        project_id="p",
        device_profile=DeviceProfileConfig(vram_gb=8.0, phase_batch_size=2),
        budgets=BudgetsConfig(max_attempts=1, max_gpu_minutes=2.5),
    )
    with WorldStore(project) as store, JobQueue(project) as queue:
        orchestrator = _orchestrator(store, queue, wire_backend("fake", store), config)
        assert orchestrator._budgets == Budgets(max_attempts=1, max_gpu_minutes=2.5)
        assert orchestrator._device == DeviceProfile(vram_gb=8.0, phase_batch_size=2)


def test_take_accept_and_override_record_feedback(project: Path, tmp_path: Path) -> None:
    _toy_project(project, tmp_path)
    p = str(project)
    _run("render", "1.1", "--backend", "fake", "-p", p)
    with WorldStore(project) as store:
        take = store.takes_for_shot(store.list_shots()[0].shot_id)[0]
        take_id = take.take_id

    assert "accepted take" in _run("take", "accept", take_id, "-p", p)
    _run("take", "override", take_id, "--reason", "close enough for the trailer", "-p", p)

    with WorldStore(project) as store:
        (verdict,) = store.verdicts_for_take(take_id)
        feedback = store.feedback_for_verdict(verdict.verdict_id)
        assert [f.action for f in feedback] == ["accept", "accept"]
        assert feedback[1].note == "override: close enough for the trailer"


def test_cli_errors_are_friendly(project: Path) -> None:
    p = str(project)
    assert "error:" in _fail("entity", "state", "add", "Ghost", "wet", "-p", p)
    assert "error:" in _fail("render", "*", "--backend", "comfyui", "-p", p)
    assert "error:" in _fail("init", p)  # already a project
    assert "no shots match" in _run("render", "9.9", "--backend", "fake", "-p", p)
