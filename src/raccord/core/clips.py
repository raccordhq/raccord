"""Synthetic clip descriptors — the fake backend's "video" format.

A synthetic clip is a JSON-serializable description of frames. The fake
backend (adapters) encodes clips; the synthetic verifier stack (lint)
decodes and rasterizes them. This module sits in core so both layers can
share the codec without an illegal import edge (I1). Deterministic,
dependency-free, CPU-only.
"""

import hashlib
import json
import math
from dataclasses import dataclass

from raccord.core.errors import RaccordError
from raccord.core.hashing import canonical_json

SYNTHETIC_CLIP_KIND = "raccord-synthetic-clip-v1"

IDENTITY_DIM = 8
"""Dimension of the synthetic identity space (see :func:`unit_hash_vector`)."""


@dataclass(frozen=True, slots=True)
class SyntheticFace:
    """One painted face: pixel box plus its identity vector.

    ``appearance`` (M5) is the subject's appearance vector — what the fake
    backend "conditioned" the subject's look on — empty for pre-M5 clips.
    """

    x0: int
    y0: int
    x1: int
    y1: int
    vector: tuple[float, ...]
    appearance: tuple[float, ...] = ()


@dataclass(frozen=True, slots=True)
class SyntheticFrame:
    """One synthetic frame: background color plus faces."""

    base_color: tuple[int, int, int]
    faces: tuple[SyntheticFace, ...] = ()


@dataclass(frozen=True, slots=True)
class SyntheticClip:
    """A whole synthetic clip."""

    fps: float
    frames: tuple[SyntheticFrame, ...]


def unit_hash_vector(data: bytes, dim: int = IDENTITY_DIM) -> tuple[float, ...]:
    """Deterministic unit vector from bytes — the synthetic identity space.

    The fake backend paints each face with the unit-hash of the reference
    blob it "conditioned" on; the synthetic reference embedder applies the
    same function to reference packs, so canon and observation agree by
    construction.
    """
    digest = hashlib.sha256(data).digest()
    raw = [float(b) - 127.5 for b in digest[:dim]]
    norm = math.sqrt(sum(v * v for v in raw))
    return tuple(v / norm for v in raw)


def encode_clip(clip: SyntheticClip) -> bytes:
    """Canonical bytes of a clip (identical clips encode identically, I2)."""
    payload = {
        "kind": SYNTHETIC_CLIP_KIND,
        "fps": clip.fps,
        "frames": [
            {
                "base_color": list(frame.base_color),
                "faces": [
                    {
                        "box": [f.x0, f.y0, f.x1, f.y1],
                        "vector": list(f.vector),
                        "appearance": list(f.appearance),
                    }
                    for f in frame.faces
                ],
            }
            for frame in clip.frames
        ],
    }
    return canonical_json(payload)


def decode_clip(data: bytes) -> SyntheticClip:
    """Inverse of :func:`encode_clip`.

    Raises:
        RaccordError: If the bytes are not a synthetic clip.
    """
    try:
        payload = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RaccordError("not a synthetic clip: undecodable payload") from exc
    if not isinstance(payload, dict) or payload.get("kind") != SYNTHETIC_CLIP_KIND:
        raise RaccordError("not a synthetic clip: kind marker missing")
    try:
        frames = tuple(
            SyntheticFrame(
                base_color=(
                    int(item["base_color"][0]),
                    int(item["base_color"][1]),
                    int(item["base_color"][2]),
                ),
                faces=tuple(
                    SyntheticFace(
                        x0=int(face["box"][0]),
                        y0=int(face["box"][1]),
                        x1=int(face["box"][2]),
                        y1=int(face["box"][3]),
                        vector=tuple(float(v) for v in face["vector"]),
                        appearance=tuple(float(v) for v in face.get("appearance", [])),
                    )
                    for face in item["faces"]
                ),
            )
            for item in payload["frames"]
        )
        return SyntheticClip(fps=float(payload["fps"]), frames=frames)
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise RaccordError(f"malformed synthetic clip: {exc}") from exc
