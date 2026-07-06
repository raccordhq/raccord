"""Build an NLE-ready export from a project's accepted takes (M8).

Accepted takes only, in story order. One media file per shot lands in
``<out>/media`` under a human-readable deterministic name
(``s04_sh02_t3_91c2.mp4``); the timeline references it relatively, so the
export directory is portable and repeated exports of the same accepted set
are byte-identical. Shots without an accepted take become labeled gaps and
are listed in the export report — a hole in the cut is a visible outcome,
never a silent drop.

EDL and FCPXML are produced through OpenTimelineIO adapters from the same
in-memory timeline the native ``.otio`` serializes.
"""

import json
import os
import shutil
from dataclasses import dataclass
from fnmatch import fnmatch
from pathlib import Path

import opentimelineio as otio
from pydantic import JsonValue

from raccord.core.errors import RaccordError
from raccord.core.storypos import StoryPos
from raccord.world.shots import Shot
from raccord.world.store import TakeRecord, WorldStore

EXPORT_FORMATS: dict[str, str] = {"otio": ".otio", "edl": ".edl", "fcpxml": ".fcpxml"}
"""CLI format names → timeline file suffixes (suffix picks the OTIO adapter)."""

DEFAULT_RATE = 24.0
"""Timeline frame rate. EDL timecode requires an SMPTE rate (24/25/30/...)."""

_FALLBACK_GAP_FRAMES = 48


@dataclass(frozen=True, slots=True)
class ExportedClip:
    """One accepted take as it appears in the export."""

    shot_id: str
    story_pos: StoryPos
    take_id: str
    media_name: str
    frames: int
    bundle_hash: str
    classification: str
    attempts: int


@dataclass(frozen=True, slots=True)
class ExportGap:
    """A shot that exported as a labeled gap instead of media."""

    shot_id: str
    story_pos: StoryPos
    reason: str


@dataclass(frozen=True, slots=True)
class ExportReport:
    """What one export produced: timeline file, clips, gaps."""

    format: str
    timeline_path: Path
    clips: tuple[ExportedClip, ...]
    gaps: tuple[ExportGap, ...]


def export_takes(
    store: WorldStore,
    pattern: str,
    fmt: str,
    out_dir: Path,
    rate: float = DEFAULT_RATE,
) -> ExportReport:
    """Export the accepted takes of matching shots as media + timeline.

    A take counts as accepted when the latest human feedback across its
    verdicts is an ``accept`` (a later reject rescinds); of a shot's
    accepted takes, the most recently accepted one exports.

    Args:
        store: The project's world store.
        pattern: fnmatch pattern over story positions (``"4.*"``).
        fmt: ``otio`` | ``edl`` | ``fcpxml``.
        out_dir: Output directory; media lands in ``<out_dir>/media``.
        rate: Timeline frame rate; EDL requires an SMPTE rate.

    Returns:
        The export report (also written to ``<out_dir>/export_report.json``).

    Raises:
        RaccordError: On an unknown format, no matching shots, or an OTIO
            adapter failure (e.g. a non-SMPTE rate for EDL).
    """
    if fmt not in EXPORT_FORMATS:
        raise RaccordError(f"unknown export format {fmt!r}; expected {sorted(EXPORT_FORMATS)}")
    shots = [shot for shot in store.list_shots() if fnmatch(str(shot.story_pos), pattern)]
    if not shots:
        raise RaccordError(f"no shots match {pattern!r}")

    accepted = _accepted_takes(store)
    media_dir = out_dir / "media"
    media_dir.mkdir(parents=True, exist_ok=True)

    clips: list[ExportedClip] = []
    gaps: list[ExportGap] = []
    items: list[tuple[Shot, ExportedClip | None]] = []
    for shot in shots:  # list_shots is story-ordered
        takes = store.takes_for_shot(shot.shot_id)
        take = _pick(takes, accepted)
        if take is None:
            reason = "no accepted take" if takes else "never rendered"
            gaps.append(ExportGap(shot_id=shot.shot_id, story_pos=shot.story_pos, reason=reason))
            items.append((shot, None))
            continue
        clip = _exported_clip(store, shot, take, takes)
        _place_media(store, take, media_dir / f"{clip.media_name}.mp4")
        clips.append(clip)
        items.append((shot, clip))

    timeline = _build_timeline(items, rate)
    timeline_path = out_dir / f"timeline{EXPORT_FORMATS[fmt]}"
    try:
        otio.adapters.write_to_file(timeline, str(timeline_path))
    except Exception as exc:  # OTIO adapters raise plain ValueError/etc.
        raise RaccordError(f"OTIO {fmt} adapter failed: {exc}") from exc

    report = ExportReport(
        format=fmt, timeline_path=timeline_path, clips=tuple(clips), gaps=tuple(gaps)
    )
    _write_report(report, pattern, rate, out_dir)
    return report


def _accepted_takes(store: WorldStore) -> dict[str, int]:
    """take_id → order index of its latest accept, for currently-accepted takes."""
    last_action: dict[str, tuple[str, int]] = {}
    for order, (feedback, verdict) in enumerate(store.feedback_history()):
        last_action[verdict.take_id] = (feedback.action, order)
    return {
        take_id: order for take_id, (action, order) in last_action.items() if action == "accept"
    }


def _pick(takes: tuple[TakeRecord, ...], accepted: dict[str, int]) -> TakeRecord | None:
    """The shot's most recently accepted take, or ``None``."""
    best: TakeRecord | None = None
    best_order = -1
    for take in takes:
        order = accepted.get(take.take_id, -1)
        if order > best_order:
            best, best_order = take, order
    return best if best_order >= 0 else None


def _exported_clip(
    store: WorldStore, shot: Shot, take: TakeRecord, takes: tuple[TakeRecord, ...]
) -> ExportedClip:
    verdicts = store.verdicts_for_take(take.take_id)
    classification = verdicts[-1].classification if verdicts else "unverified"
    pos = shot.story_pos
    sub = f"_{pos.sub}" if pos.sub else ""
    take_number = takes.index(take) + 1
    name = f"s{pos.scene:02d}_sh{pos.shot:02d}{sub}_t{take_number}_{take.output_blob.sha256[:4]}"
    return ExportedClip(
        shot_id=shot.shot_id,
        story_pos=pos,
        take_id=take.take_id,
        media_name=name,
        frames=_frames_of(take),
        bundle_hash=str(take.manifest.get("bundle_hash", "")),
        classification=classification,
        attempts=len(takes),
    )


def _frames_of(take: TakeRecord) -> int:
    sampler = take.manifest.get("sampler")
    frames = sampler.get("frames") if isinstance(sampler, dict) else None
    if not isinstance(frames, int) or frames <= 0:
        raise RaccordError(
            f"take {take.take_id!r} has no sampler.frames in its manifest; "
            "cannot place it on a timeline"
        )
    return frames


def _place_media(store: WorldStore, take: TakeRecord, dest: Path) -> None:
    """Hardlink the take's output blob to its media name; copy if links fail.

    The name embeds scene/shot/take/blob-prefix, so an existing destination
    is the same take from an earlier export — never overwritten (I3).
    """
    if dest.exists():
        return
    source = store.blobs.open_path(take.output_blob)
    try:
        os.link(source, dest)
    except OSError:
        shutil.copyfile(source, dest)


def _build_timeline(
    items: list[tuple[Shot, ExportedClip | None]], rate: float
) -> otio.schema.Timeline:
    timeline = otio.schema.Timeline(name="raccord export")
    track = otio.schema.Track(name="V1", kind=otio.schema.TrackKind.Video)
    timeline.tracks.append(track)
    gap_frames = _gap_frames([clip.frames for _, clip in items if clip is not None])
    for shot, clip in items:
        if clip is None:
            gap = otio.schema.Gap(
                name=f"missing {shot.story_pos}", source_range=_range(gap_frames, rate)
            )
            gap.metadata["raccord"] = {
                "shot_id": shot.shot_id,
                "story_pos": str(shot.story_pos),
                "reason": "no accepted take",
            }
            track.append(gap)
            continue
        track.append(
            otio.schema.Clip(
                name=clip.media_name,
                media_reference=otio.schema.ExternalReference(
                    target_url=f"media/{clip.media_name}.mp4",
                    available_range=_range(clip.frames, rate),
                ),
                source_range=_range(clip.frames, rate),
                metadata={
                    "raccord": {
                        "take_id": clip.take_id,
                        "bundle_hash": clip.bundle_hash,
                        "attempts": clip.attempts,
                        "verdict": {"classification": clip.classification},
                    }
                },
            )
        )
    return timeline


def _gap_frames(clip_frames: list[int]) -> int:
    """Gap length: the (lower) median of exported clip lengths, deterministic."""
    if not clip_frames:
        return _FALLBACK_GAP_FRAMES
    return sorted(clip_frames)[(len(clip_frames) - 1) // 2]


def _range(frames: int, rate: float) -> otio.opentime.TimeRange:
    return otio.opentime.TimeRange(
        start_time=otio.opentime.RationalTime(0, rate),
        duration=otio.opentime.RationalTime(frames, rate),
    )


def _write_report(report: ExportReport, pattern: str, rate: float, out_dir: Path) -> None:
    payload: dict[str, JsonValue] = {
        "format": report.format,
        "pattern": pattern,
        "rate": rate,
        "timeline": report.timeline_path.name,
        "clips": [
            {
                "story_pos": str(clip.story_pos),
                "shot_id": clip.shot_id,
                "take_id": clip.take_id,
                "media": f"media/{clip.media_name}.mp4",
                "frames": clip.frames,
                "bundle_hash": clip.bundle_hash,
                "classification": clip.classification,
                "attempts": clip.attempts,
            }
            for clip in report.clips
        ],
        "gaps": [
            {
                "story_pos": str(gap.story_pos),
                "shot_id": gap.shot_id,
                "reason": gap.reason,
            }
            for gap in report.gaps
        ],
    }
    (out_dir / "export_report.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
