"""Synthetic "videos": structured frame descriptors the lint Fakes interpret.

A fixture video is a list of :class:`FrameSpec`; rendering paints fully
deterministic pixels — background = ``base_color``, each face = a solid
marker rectangle whose color encodes ``(face_id, drift)``. Tests inject
drift precisely (e.g. rotate a face identity from frame 47 on, shift color
temperature over frames 60–90) and the Fakes recover exactly the injected
structure. No ML, no entropy beyond seeded hashes (I5, I7).

Identity geometry: ``drifted_identity(face_id, drift)`` rotates the
canonical unit vector toward an orthogonal direction by ``drift · π/2``, so
``cos_sim(canonical, drifted) == cos(drift · π/2)`` exactly — drift 0 is
canon, drift 1 is fully unrecognizable.
"""

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Self

import numpy as np
from numpy.typing import NDArray

from raccord.lint.models import Box

FRAME_HEIGHT = 48
FRAME_WIDTH = 64

MARKER_BLUE = 255
"""Reserved blue value marking face rectangles; base colors must stay below."""

IDENTITY_DIM = 8

_DRIFT_DECIMALS = 4

# Append-only marker allocation: (face_id, rounded drift) <-> pixel code.
# Codes are stable within a test run; identity vectors never depend on them.
_CODE_BY_FACE: dict[tuple[str, float], int] = {}
_FACE_BY_CODE: dict[int, tuple[str, float]] = {}


@dataclass(frozen=True)
class FaceSpec:
    """One fake face: identity, position, and injected drift."""

    face_id: str
    box: Box
    drift: float = 0.0


@dataclass(frozen=True)
class FrameSpec:
    """One synthetic frame: background color plus fake faces."""

    base_color: tuple[int, int, int]
    faces: tuple[FaceSpec, ...] = ()


def marker_code(face_id: str, drift: float) -> int:
    """The pixel code allocated to a ``(face_id, drift)`` pair."""
    key = (face_id, round(drift, _DRIFT_DECIMALS))
    if key not in _CODE_BY_FACE:
        code = len(_CODE_BY_FACE)
        if code >= 1 << 16:
            raise AssertionError("marker code space exhausted")
        _CODE_BY_FACE[key] = code
        _FACE_BY_CODE[code] = key
    return _CODE_BY_FACE[key]


def face_for_code(code: int) -> tuple[str, float]:
    """Reverse lookup: pixel code -> (face_id, drift)."""
    return _FACE_BY_CODE[code]


def _unit(seed: str) -> NDArray[np.float32]:
    digest = hashlib.sha256(seed.encode("utf-8")).digest()
    raw = np.frombuffer(digest[:IDENTITY_DIM], dtype=np.uint8).astype(np.float64)
    centered = raw - 127.5
    return (centered / np.linalg.norm(centered)).astype(np.float32)


def canonical_identity(face_id: str) -> NDArray[np.float32]:
    """The canonical (undrifted) unit identity vector of a fake face."""
    return _unit(f"face:{face_id}")


def _orthogonal(face_id: str) -> NDArray[np.float32]:
    base = _unit(f"face:{face_id}").astype(np.float64)
    other = _unit(f"face-ortho:{face_id}").astype(np.float64)
    ortho = other - float(other @ base) * base
    return (ortho / np.linalg.norm(ortho)).astype(np.float32)


def drifted_identity(face_id: str, drift: float) -> NDArray[np.float32]:
    """The identity vector after rotating canon by ``drift · π/2``."""
    angle = drift * math.pi / 2
    vector = math.cos(angle) * canonical_identity(face_id) + math.sin(angle) * _orthogonal(face_id)
    return vector.astype(np.float32)


class FixtureVideo:
    """A synthetic video: serializable frame descriptors plus a renderer."""

    def __init__(self, frames: tuple[FrameSpec, ...] | list[FrameSpec]) -> None:
        for spec in frames:
            if spec.base_color[2] >= MARKER_BLUE:
                raise AssertionError("base colors must keep blue below MARKER_BLUE")
            codes = [marker_code(f.face_id, f.drift) for f in spec.faces]
            if len(set(codes)) != len(codes):
                raise AssertionError("duplicate (face_id, drift) in one frame is ambiguous")
            for face in spec.faces:
                box = face.box
                inside = (
                    box.x0 >= 0 and box.x1 <= FRAME_WIDTH and box.y0 >= 0 and box.y1 <= FRAME_HEIGHT
                )
                if not inside:
                    raise AssertionError(f"face box {box!r} escapes the frame")
        self.frames = tuple(frames)

    @property
    def video_bytes(self) -> bytes:
        """Canonical serialization; doubles as the take's output blob content."""
        payload = [
            {
                "base_color": list(spec.base_color),
                "faces": [
                    {
                        "face_id": face.face_id,
                        "box": [face.box.x0, face.box.y0, face.box.x1, face.box.y1],
                        "drift": face.drift,
                    }
                    for face in spec.faces
                ],
            }
            for spec in self.frames
        ]
        return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")

    @classmethod
    def from_bytes(cls, video_bytes: bytes) -> Self:
        """Inverse of :attr:`video_bytes`."""
        payload = json.loads(video_bytes.decode("utf-8"))
        frames = [
            FrameSpec(
                base_color=tuple(item["base_color"]),
                faces=tuple(
                    FaceSpec(
                        face_id=face["face_id"],
                        box=Box(*face["box"]),
                        drift=face["drift"],
                    )
                    for face in item["faces"]
                ),
            )
            for item in payload
        ]
        return cls(frames)

    def render(self) -> list[NDArray[np.uint8]]:
        """Paint every frame: background color, then face marker rectangles."""
        rendered = []
        for spec in self.frames:
            frame = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
            frame[:, :] = spec.base_color
            for face in spec.faces:
                code = marker_code(face.face_id, face.drift)
                frame[face.box.y0 : face.box.y1, face.box.x0 : face.box.x1] = (
                    code & 0xFF,
                    code >> 8,
                    MARKER_BLUE,
                )
            rendered.append(frame)
        return rendered


def solid_video(
    colors: list[tuple[int, int, int]],
    faces: tuple[FaceSpec, ...] = (),
) -> FixtureVideo:
    """A video with one FrameSpec per color, all sharing the same faces."""
    return FixtureVideo([FrameSpec(base_color=color, faces=faces) for color in colors])


def ref_face_bytes(face_id: str) -> bytes:
    """Reference-pack 'image' bytes for a fake face (see FakeReferenceEmbedder)."""
    return f"ref-face:{face_id}".encode()


def ref_color_bytes(rgb: tuple[int, int, int]) -> bytes:
    """Reference-pack 'image' bytes for a location palette color."""
    return f"ref-color:{rgb[0]},{rgb[1]},{rgb[2]}".encode()


def solid_frame(rgb: tuple[int, int, int]) -> NDArray[np.uint8]:
    """A full frame of one color (the canon a ref_color reference embeds to)."""
    frame = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
    frame[:, :] = rgb
    return frame
