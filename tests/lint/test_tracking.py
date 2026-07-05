"""Greedy IoU tracking over per-frame detections."""

from hypothesis import given
from hypothesis import strategies as st

from raccord.lint.models import Box
from raccord.lint.tracking import iou, track_boxes


def test_iou_basics() -> None:
    a = Box(0, 0, 10, 10)
    assert iou(a, a) == 1.0
    assert iou(a, Box(20, 20, 30, 30)) == 0.0
    half = iou(a, Box(0, 0, 10, 5))  # covers half of a
    assert abs(half - 0.5) < 1e-9


def test_single_moving_box_forms_one_track() -> None:
    detections = [(Box(i, 0, i + 10, 10),) for i in range(6)]  # slides right slowly
    tracks = track_boxes(detections)
    assert len(tracks) == 1
    assert sorted(tracks[0].boxes) == list(range(6))


def test_two_separated_boxes_form_two_tracks() -> None:
    detections = [(Box(0, 0, 10, 10), Box(50, 50, 60, 60)) for _ in range(4)]
    tracks = track_boxes(detections)
    assert len(tracks) == 2
    for track in tracks:
        assert sorted(track.boxes) == [0, 1, 2, 3]


def test_teleporting_box_starts_a_new_track() -> None:
    detections = [
        (Box(0, 0, 10, 10),),
        (Box(0, 0, 10, 10),),
        (Box(80, 80, 90, 90),),  # no overlap with the open track
    ]
    tracks = track_boxes(detections)
    assert len(tracks) == 2
    assert sorted(tracks[0].boxes) == [0, 1]
    assert sorted(tracks[1].boxes) == [2]


def test_track_ids_are_deterministic_first_seen_order() -> None:
    detections = [
        (Box(0, 0, 10, 10), Box(50, 0, 60, 10)),
        (Box(0, 0, 10, 10), Box(50, 0, 60, 10)),
    ]
    first = track_boxes(detections)
    second = track_boxes(detections)
    assert [t.track_id for t in first] == [0, 1]
    assert [(t.track_id, t.boxes) for t in first] == [(t.track_id, t.boxes) for t in second]


_BOX = st.builds(
    lambda x, y, w, h: Box(x, y, x + w, y + h),
    st.integers(0, 90),
    st.integers(0, 90),
    st.integers(1, 30),
    st.integers(1, 30),
)


@given(st.lists(st.lists(_BOX, max_size=3).map(tuple), max_size=6))
def test_every_detection_lands_in_exactly_one_track(
    detections: list[tuple[Box, ...]],
) -> None:
    tracks = track_boxes(detections)
    per_frame_counts = [0] * len(detections)
    for track in tracks:
        for frame_idx in track.boxes:
            per_frame_counts[frame_idx] += 1
    assert per_frame_counts == [len(frame) for frame in detections]
