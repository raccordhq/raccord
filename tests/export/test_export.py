"""M8 acceptance 5: export accepted takes as media + OTIO/EDL/FCPXML timeline."""

import json
from pathlib import Path

import opentimelineio as otio
import pytest
from pydantic import JsonValue

from raccord.core.errors import RaccordError
from raccord.core.storypos import StoryPos
from raccord.export import export_takes
from raccord.world.store import VerdictClassification, WorldStore
from tests.world.fakes import character_descriptor

SAMPLER: dict[str, JsonValue] = {
    "steps": 1,
    "cfg": 1.0,
    "sampler_name": "fake",
    "scheduler": "fake",
    "width": 64,
    "height": 48,
    "frames": 32,
}


def _record(
    store: WorldStore,
    shot_id: str,
    video: bytes,
    bundle_hash: str,
    classification: VerdictClassification = "pass",
) -> tuple[str, str]:
    """One take with one verdict; returns (take_id, verdict_id)."""
    manifest: dict[str, JsonValue] = {"bundle_hash": bundle_hash, "sampler": SAMPLER, "attempt": 0}
    take_id = store.record_take(shot_id, manifest, video)
    verdict_id = store.record_verdict(take_id, classification, {"identity": 0.9})
    return take_id, verdict_id


@pytest.fixture()
def populated(store: WorldStore) -> dict[str, str]:
    """Four shots: two exportable, one never rendered, one accept-then-reject."""
    elena = store.create_entity("Elena", character_descriptor())
    ids = {}
    ids["shot1"] = store.add_shot("4.1", [elena], "close")
    ids["shot2"] = store.add_shot("4.2", [elena], "medium")
    ids["shot3"] = store.add_shot("4.3", [elena], "wide")  # never rendered → gap
    ids["shot4"] = store.add_shot("4.4", [elena], "wide")  # accept rescinded → gap

    # shot1: first take rejected, second accepted → the second exports
    _, v1 = _record(store, ids["shot1"], b"video-1a", "b1" * 32, "fail")
    store.record_verdict_feedback(v1, "reject", "off-model")
    take_1b, v1b = _record(store, ids["shot1"], b"video-1b", "1b" * 32)
    store.record_verdict_feedback(v1b, "accept")
    ids["take1"] = take_1b

    take_2, v2 = _record(store, ids["shot2"], b"video-2", "c2" * 32, "pass_with_warnings")
    store.record_verdict_feedback(v2, "accept", "good enough")
    ids["take2"] = take_2

    _, v4 = _record(store, ids["shot4"], b"video-4", "d4" * 32)
    store.record_verdict_feedback(v4, "accept")
    store.record_verdict_feedback(v4, "reject", "changed my mind")  # rescinds
    return ids


def test_otio_export_parses_orders_and_carries_metadata(
    store: WorldStore, populated: dict[str, str], tmp_path: Path
) -> None:
    out = tmp_path / "out"
    report = export_takes(store, "*", "otio", out)

    timeline = otio.adapters.read_from_file(str(report.timeline_path))
    children = [(item.schema_name(), item.name) for item in timeline.tracks[0]]
    assert [kind for kind, _ in children] == ["Clip", "Clip", "Gap", "Gap"]

    clips = list(timeline.find_clips())
    assert [c.name for c in clips] == sorted(c.name for c in clips)  # story order
    first = clips[0]
    assert first.name.startswith("s04_sh01_t2_")  # second take of shot 1 won
    meta = first.metadata["raccord"]
    assert meta["take_id"] == populated["take1"]
    assert meta["bundle_hash"] == "1b" * 32
    assert meta["attempts"] == 2
    assert meta["verdict"]["classification"] == "pass"

    media = first.media_reference
    assert media.target_url == f"media/{first.name}.mp4"  # relative, portable
    assert (out / "media" / f"{first.name}.mp4").read_bytes() == b"video-1b"


def test_gaps_labeled_and_reported(
    store: WorldStore, populated: dict[str, str], tmp_path: Path
) -> None:
    report = export_takes(store, "*", "otio", tmp_path / "out")
    assert [gap.story_pos for gap in report.gaps] == [StoryPos(4, 3), StoryPos(4, 4)]

    timeline = otio.adapters.read_from_file(str(report.timeline_path))
    gaps = [item for item in timeline.tracks[0] if item.schema_name() == "Gap"]
    assert [g.name for g in gaps] == ["missing 4.3", "missing 4.4"]

    written = json.loads((tmp_path / "out" / "export_report.json").read_text(encoding="utf-8"))
    assert [gap["story_pos"] for gap in written["gaps"]] == ["4.3", "4.4"]
    assert len(written["clips"]) == 2


def test_repeated_export_is_byte_identical(
    store: WorldStore, populated: dict[str, str], tmp_path: Path
) -> None:
    first = export_takes(store, "*", "otio", tmp_path / "one")
    second = export_takes(store, "*", "otio", tmp_path / "two")
    assert first.timeline_path.read_bytes() == second.timeline_path.read_bytes()
    assert (tmp_path / "one" / "export_report.json").read_bytes() == (
        tmp_path / "two" / "export_report.json"
    ).read_bytes()


def test_edl_and_fcpxml_produced_through_otio_adapters(
    store: WorldStore, populated: dict[str, str], tmp_path: Path
) -> None:
    edl = export_takes(store, "*", "edl", tmp_path / "edl")
    assert edl.timeline_path.suffix == ".edl"
    text = edl.timeline_path.read_text(encoding="utf-8")
    assert "s04_sh01" in text

    fcp = export_takes(store, "*", "fcpxml", tmp_path / "fcp")
    assert fcp.timeline_path.suffix == ".fcpxml"
    assert b"fcpxml" in fcp.timeline_path.read_bytes()
    # media landed for both (one file per shot with an accepted take)
    assert len(list((tmp_path / "edl" / "media").iterdir())) == 2


def test_pattern_filters_shots(
    store: WorldStore, populated: dict[str, str], tmp_path: Path
) -> None:
    report = export_takes(store, "4.1", "otio", tmp_path / "out")
    assert len(report.clips) == 1
    assert report.gaps == ()


def test_no_matching_shots_is_an_error(
    store: WorldStore, populated: dict[str, str], tmp_path: Path
) -> None:
    with pytest.raises(RaccordError, match="no shots match"):
        export_takes(store, "9.*", "otio", tmp_path / "out")


def test_unknown_format_is_an_error(
    store: WorldStore, populated: dict[str, str], tmp_path: Path
) -> None:
    with pytest.raises(RaccordError, match="avi"):
        export_takes(store, "*", "avi", tmp_path / "out")
