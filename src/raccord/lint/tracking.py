"""Greedy IoU tracking of per-frame detections (pure, deterministic)."""

from collections.abc import Sequence
from dataclasses import dataclass

from raccord.lint.models import Box

DEFAULT_IOU_THRESHOLD = 0.3


def iou(a: Box, b: Box) -> float:
    """Intersection-over-union of two boxes; 0.0 when disjoint."""
    ix0, iy0 = max(a.x0, b.x0), max(a.y0, b.y0)
    ix1, iy1 = min(a.x1, b.x1), min(a.y1, b.y1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    intersection = (ix1 - ix0) * (iy1 - iy0)
    return intersection / (a.area + b.area - intersection)


@dataclass(frozen=True, slots=True)
class Track:
    """One tracked subject: ``track_id`` in first-seen order, frame → box."""

    track_id: int
    boxes: dict[int, Box]


class _OpenTrack:
    def __init__(self, track_id: int, frame_idx: int, box: Box) -> None:
        self.track_id = track_id
        self.last_box = box
        self.boxes = {frame_idx: box}

    def extend(self, frame_idx: int, box: Box) -> None:
        self.last_box = box
        self.boxes[frame_idx] = box


def track_boxes(
    detections: Sequence[Sequence[Box]],
    iou_threshold: float = DEFAULT_IOU_THRESHOLD,
) -> tuple[Track, ...]:
    """Associate per-frame detections into tracks by greedy IoU.

    Each frame's detections are matched against open tracks' last boxes:
    candidate pairs at or above ``iou_threshold`` are taken best-first
    (ties break toward the older track, then the earlier detection — fully
    deterministic), each track and detection matching at most once per
    frame. Unmatched detections start new tracks. Tracks never close, so a
    subject may reappear after an occlusion gap if it lands close enough.

    Args:
        detections: One sequence of boxes per frame, in frame order.
        iou_threshold: Minimum IoU for a detection to extend a track.

    Returns:
        Tracks ordered by ``track_id`` (first-seen order).
    """
    tracks: list[_OpenTrack] = []
    for frame_idx, frame_detections in enumerate(detections):
        candidates = []
        for track in tracks:
            for det_idx, box in enumerate(frame_detections):
                overlap = iou(track.last_box, box)
                if overlap >= iou_threshold:
                    candidates.append((-overlap, track.track_id, det_idx))
        used_tracks: set[int] = set()
        used_detections: set[int] = set()
        by_id = {track.track_id: track for track in tracks}
        for negative_overlap, track_id, det_idx in sorted(candidates):
            del negative_overlap
            if track_id in used_tracks or det_idx in used_detections:
                continue
            used_tracks.add(track_id)
            used_detections.add(det_idx)
            by_id[track_id].extend(frame_idx, frame_detections[det_idx])
        for det_idx, box in enumerate(frame_detections):
            if det_idx not in used_detections:
                tracks.append(_OpenTrack(len(tracks), frame_idx, box))
    return tuple(Track(track_id=t.track_id, boxes=dict(t.boxes)) for t in tracks)
