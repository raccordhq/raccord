"""M8: raccord export end-to-end — render (fake), accept, export, reopen."""

from pathlib import Path

import opentimelineio as otio
import pytest
from typer.testing import CliRunner

from raccord.cli.app import app
from raccord.world.store import WorldStore
from tests.world.fakes import character_descriptor

runner = CliRunner()


def _run(*args: str) -> str:
    result = runner.invoke(app, list(args))
    assert result.exit_code == 0, f"{args}: {result.output}"
    return result.output


@pytest.fixture()
def rendered_project(tmp_path: Path) -> Path:
    root = tmp_path / "movie"
    _run("init", str(root))
    p = str(root)
    ref = tmp_path / "elena.ref"
    ref.write_bytes(b"synthetic-ref-elena")
    descriptor = character_descriptor().model_dump_json()
    _run("entity", "add", "Elena", "--kind", "character", "--descriptor", descriptor, "-p", p)
    _run("entity", "ref", "add", "Elena", "default", str(ref), "-p", p)
    _run("shot", "add", "4.1", "--entities", "Elena", "-p", p)
    _run("shot", "add", "4.2", "--entities", "Elena", "-p", p)  # never accepted → gap
    _run("render", "4.1", "--backend", "fake", "-p", p)
    with WorldStore(root) as store:
        shot = next(s for s in store.list_shots() if str(s.story_pos) == "4.1")
        take = store.takes_for_shot(shot.shot_id)[-1]
    _run("take", "accept", take.take_id, "-p", p)
    return root


def test_export_command_writes_timeline_media_and_gaps(
    rendered_project: Path, tmp_path: Path
) -> None:
    out = tmp_path / "cut"
    output = _run("export", "*", "--format", "otio", "--dir", str(out), "-p", str(rendered_project))
    assert "exported 1 clip(s)" in output
    assert "4.2" in output  # the gap is reported

    timeline = otio.adapters.read_from_file(str(out / "timeline.otio"))
    clips = list(timeline.find_clips())
    assert len(clips) == 1
    media = out / "media" / f"{clips[0].name}.mp4"
    with WorldStore(rendered_project) as store:
        shot = next(s for s in store.list_shots() if str(s.story_pos) == "4.1")
        take = store.takes_for_shot(shot.shot_id)[-1]
        assert media.read_bytes() == store.blobs.get(take.output_blob)
    assert (out / "export_report.json").is_file()


def test_export_command_edl(rendered_project: Path, tmp_path: Path) -> None:
    out = tmp_path / "cut-edl"
    _run("export", "4.1", "--format", "edl", "--dir", str(out), "-p", str(rendered_project))
    assert (out / "timeline.edl").read_text(encoding="utf-8").startswith("TITLE:")
