"""Synthetic "videos": structured frame descriptors the lint Fakes interpret.

A fixture video is a list of :class:`FrameSpec`; rendering paints fully
deterministic pixels — background = ``base_color``, each face = a solid
marker rectangle whose color encodes ``(face_id, drift)``, each object
(M5) a rectangle encoding ``(label, appearance drift)``, and an optional
per-frame style marker pixel at (0, 0) encoding ``(style_id, drift)``.
Tests inject drift precisely (e.g. rotate a face identity from frame 47 on,
mutate a wardrobe over frames 60–90) and the Fakes recover exactly the
injected structure. No ML, no entropy beyond seeded hashes (I5, I7).

Vector geometry (identity, appearance, and style alike): the drifted vector
rotates the canonical unit vector toward an orthogonal direction by
``drift · π/2``, so ``cos_sim(canonical, drifted) == cos(drift · π/2)``
exactly — drift 0 is canon, drift 1 is fully unrecognizable.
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
"""Reserved blue value marking face rectangles."""

OBJECT_BLUE = 254
"""Reserved blue value marking object (prop/subject) rectangles (M5)."""

STYLE_BLUE = 253
"""Reserved blue value of the per-frame style marker pixel at (0, 0) (M5)."""

DEPTH_BLUE = 252
"""Reserved blue value of the per-frame depth marker pixel at (1, 0) (M6).

Base colors must keep blue below this lowest reserved value.
"""

IDENTITY_DIM = 8

_DRIFT_DECIMALS = 4

# Append-only marker allocation: (key, rounded drift) <-> pixel code, one
# table per marker channel. Codes are stable within a test run; the vectors
# never depend on them. Object keys carry the subject's facing (M6) so the
# pose fake can recover it from pixels alone.
_CODE_BY_FACE: dict[tuple[str, float], int] = {}
_FACE_BY_CODE: dict[int, tuple[str, float]] = {}
_CODE_BY_OBJECT: dict[tuple[str, float, str], int] = {}
_OBJECT_BY_CODE: dict[int, tuple[str, float, str]] = {}
_CODE_BY_STYLE: dict[tuple[str, float], int] = {}
_STYLE_BY_CODE: dict[int, tuple[str, float]] = {}
_CODE_BY_DEPTH: dict[str, int] = {}
_DEPTH_BY_CODE: dict[int, str] = {}


@dataclass(frozen=True)
class FaceSpec:
    """One fake face: identity, position, and injected drift."""

    face_id: str
    box: Box
    drift: float = 0.0


@dataclass(frozen=True)
class ObjectSpec:
    """One fake detectable object: label, position, appearance drift (M5).

    ``facing`` (M6) is the subject's horizontal facing direction for the
    pose fake: ``"left"``/``"right"``, or ``""`` for objects whose pose is
    never queried.
    """

    label: str
    box: Box
    drift: float = 0.0
    facing: str = ""


@dataclass(frozen=True)
class StyleSpec:
    """The frame-wide look: style identity and injected wobble (M5)."""

    style_id: str
    drift: float = 0.0


@dataclass(frozen=True)
class FrameSpec:
    """One synthetic frame: background, faces, objects, style, depth layout.

    ``depth`` (M6) is the frame's gross-layout label: frames with the same
    label get identical fake depth maps, different labels get uncorrelated
    ones.
    """

    base_color: tuple[int, int, int]
    faces: tuple[FaceSpec, ...] = ()
    objects: tuple[ObjectSpec, ...] = ()
    style: StyleSpec | None = None
    depth: str | None = None


def _allocate(
    forward: dict[tuple[str, float], int],
    reverse: dict[int, tuple[str, float]],
    key: str,
    drift: float,
) -> int:
    pair = (key, round(drift, _DRIFT_DECIMALS))
    if pair not in forward:
        code = len(forward)
        if code >= 1 << 16:
            raise AssertionError("marker code space exhausted")
        forward[pair] = code
        reverse[code] = pair
    return forward[pair]


def marker_code(face_id: str, drift: float) -> int:
    """The pixel code allocated to a ``(face_id, drift)`` pair."""
    return _allocate(_CODE_BY_FACE, _FACE_BY_CODE, face_id, drift)


def face_for_code(code: int) -> tuple[str, float]:
    """Reverse lookup: pixel code -> (face_id, drift)."""
    return _FACE_BY_CODE[code]


def object_code(label: str, drift: float, facing: str = "") -> int:
    """The pixel code allocated to an object ``(label, drift, facing)`` triple."""
    key = (label, round(drift, _DRIFT_DECIMALS), facing)
    if key not in _CODE_BY_OBJECT:
        code = len(_CODE_BY_OBJECT)
        if code >= 1 << 16:
            raise AssertionError("marker code space exhausted")
        _CODE_BY_OBJECT[key] = code
        _OBJECT_BY_CODE[code] = key
    return _CODE_BY_OBJECT[key]


def object_for_code(code: int) -> tuple[str, float, str]:
    """Reverse lookup: pixel code -> (label, drift, facing)."""
    return _OBJECT_BY_CODE[code]


def depth_code(label: str) -> int:
    """The pixel code allocated to a depth layout label."""
    if label not in _CODE_BY_DEPTH:
        code = len(_CODE_BY_DEPTH)
        if code >= 1 << 16:
            raise AssertionError("marker code space exhausted")
        _CODE_BY_DEPTH[label] = code
        _DEPTH_BY_CODE[code] = label
    return _CODE_BY_DEPTH[label]


def depth_for_code(code: int) -> str:
    """Reverse lookup: pixel code -> depth layout label."""
    return _DEPTH_BY_CODE[code]


def style_code(style_id: str, drift: float) -> int:
    """The pixel code allocated to a style ``(style_id, drift)`` pair."""
    return _allocate(_CODE_BY_STYLE, _STYLE_BY_CODE, style_id, drift)


def style_for_code(code: int) -> tuple[str, float]:
    """Reverse lookup: pixel code -> (style_id, drift)."""
    return _STYLE_BY_CODE[code]


def _unit(seed: str) -> NDArray[np.float32]:
    digest = hashlib.sha256(seed.encode("utf-8")).digest()
    raw = np.frombuffer(digest[:IDENTITY_DIM], dtype=np.uint8).astype(np.float64)
    centered = raw - 127.5
    return (centered / np.linalg.norm(centered)).astype(np.float32)


def _orthogonal(namespace: str, key: str) -> NDArray[np.float32]:
    base = _unit(f"{namespace}:{key}").astype(np.float64)
    other = _unit(f"{namespace}-ortho:{key}").astype(np.float64)
    ortho = other - float(other @ base) * base
    return (ortho / np.linalg.norm(ortho)).astype(np.float32)


def _rotated(namespace: str, key: str, drift: float) -> NDArray[np.float32]:
    angle = drift * math.pi / 2
    canon = _unit(f"{namespace}:{key}")
    vector = math.cos(angle) * canon + math.sin(angle) * _orthogonal(namespace, key)
    return vector.astype(np.float32)


def canonical_identity(face_id: str) -> NDArray[np.float32]:
    """The canonical (undrifted) unit identity vector of a fake face."""
    return _unit(f"face:{face_id}")


def drifted_identity(face_id: str, drift: float) -> NDArray[np.float32]:
    """The identity vector after rotating canon by ``drift · π/2``."""
    return _rotated("face", face_id, drift)


def canonical_appearance(label: str) -> NDArray[np.float32]:
    """The canonical (unmutated) unit appearance vector of a fake object."""
    return _unit(f"object:{label}")


def drifted_appearance(label: str, drift: float) -> NDArray[np.float32]:
    """The appearance vector after rotating canon by ``drift · π/2``."""
    return _rotated("object", label, drift)


def canonical_style(style_id: str) -> NDArray[np.float32]:
    """The canonical (unwobbled) unit style vector of a fake project look."""
    return _unit(f"style:{style_id}")


def drifted_style(style_id: str, drift: float) -> NDArray[np.float32]:
    """The style vector after rotating canon by ``drift · π/2``."""
    return _rotated("style", style_id, drift)


class FixtureVideo:
    """A synthetic video: serializable frame descriptors plus a renderer."""

    def __init__(self, frames: tuple[FrameSpec, ...] | list[FrameSpec]) -> None:
        for spec in frames:
            if spec.base_color[2] >= DEPTH_BLUE:
                raise AssertionError("base colors must keep blue below DEPTH_BLUE")
            codes = [marker_code(f.face_id, f.drift) for f in spec.faces]
            if len(set(codes)) != len(codes):
                raise AssertionError("duplicate (face_id, drift) in one frame is ambiguous")
            object_codes = [object_code(o.label, o.drift, o.facing) for o in spec.objects]
            if len(set(object_codes)) != len(object_codes):
                raise AssertionError("duplicate (label, drift, facing) in one frame is ambiguous")
            for box in [f.box for f in spec.faces] + [o.box for o in spec.objects]:
                inside = (
                    box.x0 >= 0 and box.x1 <= FRAME_WIDTH and box.y0 >= 0 and box.y1 <= FRAME_HEIGHT
                )
                if not inside:
                    raise AssertionError(f"marker box {box!r} escapes the frame")
                if spec.style is not None and box.x0 == 0 and box.y0 == 0:
                    raise AssertionError("a marker box may not cover the style pixel at (0, 0)")
                if spec.depth is not None and box.x0 <= 1 < box.x1 and box.y0 == 0:
                    raise AssertionError("a marker box may not cover the depth pixel at (1, 0)")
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
                "objects": [
                    {
                        "label": obj.label,
                        "box": [obj.box.x0, obj.box.y0, obj.box.x1, obj.box.y1],
                        "drift": obj.drift,
                        "facing": obj.facing,
                    }
                    for obj in spec.objects
                ],
                "style": (
                    None
                    if spec.style is None
                    else {"style_id": spec.style.style_id, "drift": spec.style.drift}
                ),
                "depth": spec.depth,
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
                objects=tuple(
                    ObjectSpec(
                        label=obj["label"],
                        box=Box(*obj["box"]),
                        drift=obj["drift"],
                        facing=obj.get("facing", ""),
                    )
                    for obj in item.get("objects", [])
                ),
                style=(
                    None
                    if item.get("style") is None
                    else StyleSpec(style_id=item["style"]["style_id"], drift=item["style"]["drift"])
                ),
                depth=item.get("depth"),
            )
            for item in payload
        ]
        return cls(frames)

    def render(self) -> list[NDArray[np.uint8]]:
        """Paint every frame: background, marker pixels, marker rectangles."""
        rendered = []
        for spec in self.frames:
            frame = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
            frame[:, :] = spec.base_color
            if spec.style is not None:
                code = style_code(spec.style.style_id, spec.style.drift)
                frame[0, 0] = (code & 0xFF, code >> 8, STYLE_BLUE)
            if spec.depth is not None:
                code = depth_code(spec.depth)
                frame[0, 1] = (code & 0xFF, code >> 8, DEPTH_BLUE)
            for face in spec.faces:
                code = marker_code(face.face_id, face.drift)
                frame[face.box.y0 : face.box.y1, face.box.x0 : face.box.x1] = (
                    code & 0xFF,
                    code >> 8,
                    MARKER_BLUE,
                )
            for obj in spec.objects:
                code = object_code(obj.label, obj.drift, obj.facing)
                frame[obj.box.y0 : obj.box.y1, obj.box.x0 : obj.box.x1] = (
                    code & 0xFF,
                    code >> 8,
                    OBJECT_BLUE,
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


def ref_object_bytes(label: str) -> bytes:
    """Reference-pack 'image' bytes for a fake object (see FakeReferenceEmbedder)."""
    return f"ref-object:{label}".encode()


def ref_style_bytes(style_id: str) -> bytes:
    """Reference-pack 'image' bytes for a fake project style."""
    return f"ref-style:{style_id}".encode()


def solid_frame(rgb: tuple[int, int, int]) -> NDArray[np.uint8]:
    """A full frame of one color (the canon a ref_color reference embeds to)."""
    frame = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
    frame[:, :] = rgb
    return frame
