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
from collections.abc import Iterator, Mapping, Sequence
from io import BytesIO

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from pydantic import JsonValue

from raccord.lint.features import COLOR_FEATURE_DIM, color_features
from raccord.lint.models import Box, Pose
from tests.lint.fixtures import (
    DEPTH_BLUE,
    MARKER_BLUE,
    OBJECT_BLUE,
    STYLE_BLUE,
    FixtureVideo,
    canonical_appearance,
    canonical_identity,
    canonical_style,
    depth_for_code,
    drifted_appearance,
    drifted_identity,
    drifted_style,
    face_for_code,
    object_for_code,
    solid_frame,
    style_for_code,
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


class FakeObjectDetector:
    """Recovers labelled object rectangles by scanning object-marker pixels."""

    def detect(self, frame: NDArray[np.uint8], labels: Sequence[str]) -> tuple[Box, ...]:
        wanted = set(labels)
        mask = frame[:, :, 2] == OBJECT_BLUE
        if not mask.any():
            return ()
        codes = frame[:, :, 0].astype(np.int32) + (frame[:, :, 1].astype(np.int32) << 8)
        boxes = []
        for code in np.unique(codes[mask]):
            label, _drift, _facing = object_for_code(int(code))
            if label not in wanted:
                continue
            ys, xs = np.nonzero(mask & (codes == code))
            boxes.append(Box(int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
        return tuple(sorted(boxes, key=lambda b: (b.x0, b.y0)))


class FakeAppearanceEmbedder:
    """Decodes PNG crops/frames back to their drifted appearance/style vectors.

    The check side of the M5 appearance pair: subject crops carry object
    markers (-> drifted appearance vector), full frames carry the style
    marker pixel at (0, 0) (-> drifted style vector). The world side is
    ``FakeReferenceEmbedder("appearance")``, which maps reference bytes to
    the matching canonical vectors.
    """

    @property
    def model_id(self) -> str:
        return "fake-appearance-v1"

    def embed_image(self, png_bytes: bytes) -> NDArray[np.float32]:
        array = np.asarray(Image.open(BytesIO(png_bytes)).convert("RGB"), dtype=np.uint8)
        corner = array[0, 0]
        code = int(corner[0]) + (int(corner[1]) << 8)
        if int(corner[2]) == STYLE_BLUE:
            style_id, drift = style_for_code(code)
            return drifted_style(style_id, drift)
        if int(corner[2]) == OBJECT_BLUE:
            label, drift, _facing = object_for_code(code)
            return drifted_appearance(label, drift)
        raise AssertionError("bytes are neither a subject crop nor a style-marked frame")


class FakePoseEstimator:
    """Recovers a subject's facing from its object marker (M6).

    The keypoint set is minimal (the box center) — the geometry check only
    consumes the facing vector; a real pose model would return a skeleton.
    """

    def pose(self, frame: NDArray[np.uint8], box: Box) -> Pose:
        center = frame[(box.y0 + box.y1) // 2, (box.x0 + box.x1) // 2]
        if int(center[2]) != OBJECT_BLUE:
            raise AssertionError("box center is not a fixture object marker")
        _label, _drift, facing = object_for_code(int(center[0]) + (int(center[1]) << 8))
        if facing not in ("left", "right"):
            raise AssertionError("fixture object declares no facing; pose is undefined")
        direction = -1.0 if facing == "left" else 1.0
        cx = (box.x0 + box.x1) / 2.0
        cy = (box.y0 + box.y1) / 2.0
        return Pose(keypoints=((cx, cy),), facing=(direction, 0.0))


FAKE_DEPTH_ROWS = 6
FAKE_DEPTH_COLS = 8


class FakeDepthEstimator:
    """Deterministic low-res depth maps from the frame's depth marker (M6).

    Identical layout labels produce identical maps; different labels
    produce uncorrelated ones. Frames without a depth marker return a flat
    map (no layout signal).
    """

    def depth_map(self, frame: NDArray[np.uint8]) -> NDArray[np.float32]:
        marker = frame[0, 1]
        if int(marker[2]) != DEPTH_BLUE:
            return np.zeros((FAKE_DEPTH_ROWS, FAKE_DEPTH_COLS), dtype=np.float32)
        label = depth_for_code(int(marker[0]) + (int(marker[1]) << 8))
        cells = FAKE_DEPTH_ROWS * FAKE_DEPTH_COLS
        digest = hashlib.sha256(f"depth:{label}".encode()).digest()
        raw = np.frombuffer((digest * (cells // len(digest) + 1))[:cells], dtype=np.uint8)
        grid = raw.astype(np.float32) / 255.0
        return grid.reshape(FAKE_DEPTH_ROWS, FAKE_DEPTH_COLS)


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
    to take frames. For the ``appearance`` kind (M5), ``ref-face:<id>`` and
    ``ref-object:<label>`` embed to the canonical appearance vector of that
    key and ``ref-style:<id>`` to the canonical style vector — the canon the
    check-side ``FakeAppearanceEmbedder`` drifts away from. Everything else
    is a deterministic hash vector.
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
        if self._kind == "appearance":
            if text.startswith("ref-face:"):
                return canonical_appearance(text.removeprefix("ref-face:"))
            if text.startswith("ref-object:"):
                return canonical_appearance(text.removeprefix("ref-object:"))
            if text.startswith("ref-style:"):
                return canonical_style(text.removeprefix("ref-style:"))
        return _hash_vector(f"{self._kind}:{text}", COLOR_FEATURE_DIM)


class FakeJudge:
    """VLMJudge fake answering from fixture metadata (M7).

    ``answers`` maps a question substring (typically the semantic condition
    text) to a schema answer (``yes``/``no``/``unsure``); unmatched
    questions answer ``unsure``. ``garbage_first`` returns schema-violating
    payloads for the first N asks to exercise the retry-then-undecidable
    path. Every ask is recorded for rationing assertions.
    """

    def __init__(self, answers: Mapping[str, str], *, garbage_first: int = 0) -> None:
        self._answers = dict(answers)
        self._garbage = garbage_first
        self.asked: list[str] = []

    @property
    def model_id(self) -> str:
        return "fake-vlm-judge-v1"

    def ask(
        self,
        frames: Sequence[NDArray[np.uint8]],
        question: str,
        json_schema: Mapping[str, JsonValue],
    ) -> JsonValue:
        del frames, json_schema
        self.asked.append(question)
        if self._garbage > 0:
            self._garbage -= 1
            return {"verdict": "definitely"}  # violates the answer schema
        for needle, answer in self._answers.items():
            if needle in question:
                return {"answer": answer}
        return {"answer": "unsure"}
