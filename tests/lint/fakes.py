"""Deterministic lint fakes driven by fixture metadata (I5: no GPU/network).

The fakes interpret exactly what :mod:`tests.lint.fixtures` renders:
``FakeVideoReader`` decodes the serialized frame descriptors,
``FakeFaceDetector`` recovers face rectangles from marker pixels,
``FakeFaceEmbedder`` decodes a crop's marker back to its drifted identity
vector, and ``FakeReferenceEmbedder`` gives world-store reference packs the
matching canonical vectors — so canon and per-frame observations live in the
same deterministic space, exactly like a real ArcFace pair would.
"""

import hashlib
from collections.abc import Iterator

import numpy as np
from numpy.typing import NDArray

from raccord.lint.features import COLOR_FEATURE_DIM, color_features
from raccord.lint.models import Box
from tests.lint.fixtures import (
    MARKER_BLUE,
    FixtureVideo,
    canonical_identity,
    drifted_identity,
    face_for_code,
    solid_frame,
)


class FakeVideoReader:
    """Decodes fixture video bytes back into rendered frames."""

    def frames(self, video_bytes: bytes) -> Iterator[NDArray[np.uint8]]:
        yield from FixtureVideo.from_bytes(video_bytes).render()

    def fps(self, video_bytes: bytes) -> float:
        del video_bytes
        return 16.0

    def frame_count(self, video_bytes: bytes) -> int:
        return len(FixtureVideo.from_bytes(video_bytes).frames)


class FakeFaceDetector:
    """Recovers face rectangles by scanning for marker-blue pixels."""

    def detect(self, frame: NDArray[np.uint8]) -> tuple[Box, ...]:
        mask = frame[:, :, 2] == MARKER_BLUE
        if not mask.any():
            return ()
        codes = frame[:, :, 0].astype(np.int32) + (frame[:, :, 1].astype(np.int32) << 8)
        boxes = []
        for code in np.unique(codes[mask]):
            ys, xs = np.nonzero(mask & (codes == code))
            boxes.append(Box(int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
        return tuple(sorted(boxes, key=lambda b: (b.x0, b.y0)))


class FakeFaceEmbedder:
    """Decodes a face crop's marker color into its drifted identity vector."""

    @property
    def model_id(self) -> str:
        return "fake-arcface-v1"

    def embed(self, crop: NDArray[np.uint8]) -> NDArray[np.float32]:
        center = crop[crop.shape[0] // 2, crop.shape[1] // 2]
        if int(center[2]) != MARKER_BLUE:
            raise AssertionError("crop center is not a fixture face marker")
        face_id, drift = face_for_code(int(center[0]) + (int(center[1]) << 8))
        return drifted_identity(face_id, drift)


class FakeFixtureFrameExtractor:
    """M2 FrameExtractor fake over fixture videos.

    Each extracted "PNG" is the one-frame fixture serialization of that
    frame — self-describing bytes any other fixture-aware fake can decode.
    """

    def extract_last_frames(self, video_bytes: bytes, count: int) -> list[bytes]:
        video = FixtureVideo.from_bytes(video_bytes)
        return [FixtureVideo([spec]).video_bytes for spec in video.frames[-count:]]


def tail_pairs(video: FixtureVideo, count: int) -> list[tuple[bytes, NDArray[np.uint8]]]:
    """(encoded bytes, decoded frame) pairs for a video's trailing frames.

    Exactly what the M4 orchestrator will assemble before building a
    TailStabilityScorer: the encoded forms chain_policy will score, paired
    with their decoded pixels.
    """
    encoded = FakeFixtureFrameExtractor().extract_last_frames(video.video_bytes, count)
    decoded = video.render()[-count:]
    return list(zip(encoded, decoded, strict=True))


def _hash_vector(seed: str, dim: int) -> NDArray[np.float32]:
    digest = hashlib.sha256(seed.encode("utf-8")).digest()
    raw = np.frombuffer((digest * (dim // len(digest) + 1))[:dim], dtype=np.uint8)
    return (raw.astype(np.float32) / 255.0).copy()


class FakeReferenceEmbedder:
    """World-store embedder fake that understands fixture reference bytes.

    ``ref-face:<id>`` references embed (for the ``identity`` kind) to the
    face's canonical identity vector; ``ref-color:<r>,<g>,<b>`` references
    embed (for the ``color_signature`` kind) to the color features of a
    solid frame of that color — the same function the color check applies
    to take frames. Everything else is a deterministic hash vector.
    """

    def __init__(self, kind: str) -> None:
        self._kind = kind

    @property
    def model_id(self) -> str:
        return f"fake-{self._kind}-ref-v1"

    def embed_image(self, png_bytes: bytes) -> NDArray[np.float32]:
        text = png_bytes.decode("utf-8", errors="replace")
        if text.startswith("ref-face:") and self._kind == "identity":
            return canonical_identity(text.removeprefix("ref-face:"))
        if text.startswith("ref-color:") and self._kind == "color_signature":
            r, g, b = (int(part) for part in text.removeprefix("ref-color:").split(","))
            return color_features(solid_frame((r, g, b)))
        return _hash_vector(f"{self._kind}:{text}", COLOR_FEATURE_DIM)
