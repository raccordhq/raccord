"""The fixture/fake contract: what tests inject is exactly what fakes recover."""

import math

import numpy as np

from raccord.lint.features import color_features
from raccord.lint.models import Box
from tests.lint.fakes import (
    FakeFaceDetector,
    FakeFaceEmbedder,
    FakeReferenceEmbedder,
    FakeVideoReader,
)
from tests.lint.fixtures import (
    FaceSpec,
    FixtureVideo,
    FrameSpec,
    canonical_identity,
    drifted_identity,
    ref_color_bytes,
    ref_face_bytes,
    solid_frame,
)

ELENA_BOX = Box(10, 8, 26, 28)
MARCO_BOX = Box(40, 20, 56, 40)


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def test_video_round_trips_through_bytes() -> None:
    video = FixtureVideo(
        [
            FrameSpec(base_color=(90, 90, 90), faces=(FaceSpec("elena", ELENA_BOX),)),
            FrameSpec(base_color=(91, 90, 89), faces=(FaceSpec("elena", ELENA_BOX, drift=0.5),)),
        ]
    )
    decoded = FixtureVideo.from_bytes(video.video_bytes)
    assert decoded.frames == video.frames

    reader = FakeVideoReader()
    frames = list(reader.frames(video.video_bytes))
    assert len(frames) == reader.frame_count(video.video_bytes) == 2
    np.testing.assert_array_equal(frames[0], video.render()[0])
    assert reader.fps(video.video_bytes) > 0


def test_detector_recovers_injected_boxes_exactly() -> None:
    frame_spec = FrameSpec(
        base_color=(120, 100, 80),
        faces=(FaceSpec("elena", ELENA_BOX), FaceSpec("marco", MARCO_BOX)),
    )
    frame = FixtureVideo([frame_spec]).render()[0]
    assert FakeFaceDetector().detect(frame) == (ELENA_BOX, MARCO_BOX)
    assert FakeFaceDetector().detect(solid_frame((120, 100, 80))) == ()


def test_embedder_decodes_drift_as_exact_rotation() -> None:
    for drift in (0.0, 0.3, 0.8):
        frame = FixtureVideo(
            [FrameSpec(base_color=(90, 90, 90), faces=(FaceSpec("elena", ELENA_BOX, drift),))]
        ).render()[0]
        crop = frame[ELENA_BOX.y0 : ELENA_BOX.y1, ELENA_BOX.x0 : ELENA_BOX.x1]
        vector = FakeFaceEmbedder().embed(crop)
        expected = math.cos(drift * math.pi / 2)
        assert abs(_cos(canonical_identity("elena"), vector) - expected) < 1e-6


def test_identities_are_distinct_and_unit_length() -> None:
    elena = canonical_identity("elena")
    marco = canonical_identity("marco")
    assert abs(float(np.linalg.norm(elena)) - 1.0) < 1e-6
    assert _cos(elena, marco) < 0.9
    assert _cos(drifted_identity("elena", 1.0), elena) < 1e-6  # fully rotated away


def test_reference_embedders_match_the_check_side_canon() -> None:
    identity = FakeReferenceEmbedder("identity")
    np.testing.assert_array_equal(
        identity.embed_image(ref_face_bytes("elena")), canonical_identity("elena")
    )
    color = FakeReferenceEmbedder("color_signature")
    np.testing.assert_array_equal(
        color.embed_image(ref_color_bytes((30, 40, 50))),
        color_features(solid_frame((30, 40, 50))),
    )
    # unknown content still embeds deterministically (any kind, any bytes)
    appearance = FakeReferenceEmbedder("appearance")
    np.testing.assert_array_equal(
        appearance.embed_image(b"whatever"), appearance.embed_image(b"whatever")
    )
