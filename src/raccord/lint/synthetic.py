"""Synthetic verifier stack: decode, rasterize, and verify fake-backend clips.

CPU-only production code (no heavy deps, I5-clean): the fake backend's
counterpart on the verify side. Provides the world-side reference embedders
whose canon matches the fake backend's painted faces by construction
(``identity`` embeds a reference image to ``unit_hash_vector`` of its
bytes — exactly the vector the backend paints for that blob).

Rasterization is marker-based like a real decode would be pixel-based:
frame index rides in pixel ``(0, 0)``; each face rectangle carries a code
resolving to its identity vector through the clip's face table.
"""

from collections.abc import Iterator

import numpy as np
from numpy.typing import NDArray

from raccord.core.clips import SyntheticClip, decode_clip, encode_clip, unit_hash_vector
from raccord.core.errors import RaccordError
from raccord.lint.color import ColorLightingCheck
from raccord.lint.identity import IdentityCheck
from raccord.lint.index import StoreIndex
from raccord.lint.models import Box, ContractView, Verdict
from raccord.lint.scoring import TailStabilityScorer
from raccord.lint.verdict import VerdictEngine
from raccord.world.ports import EMBEDDING_KINDS, Embedder, EmbeddingKind
from raccord.world.store import WorldStore

FRAME_WIDTH = 64
FRAME_HEIGHT = 48

_INDEX_BLUE = 254
_FACE_BLUE = 255


def _face_table(clip: SyntheticClip) -> dict[tuple[float, ...], int]:
    codes: dict[tuple[float, ...], int] = {}
    for frame in clip.frames:
        for face in frame.faces:
            if face.vector not in codes:
                codes[face.vector] = len(codes)
    if len(codes) >= 1 << 16:
        raise RaccordError("synthetic clip has too many distinct faces")
    return codes


def render_frames(clip: SyntheticClip) -> list[NDArray[np.uint8]]:
    """Rasterize a clip: base color, frame-index marker, face rectangles.

    Raises:
        RaccordError: If a base color collides with marker blues or a face
            box escapes the frame.
    """
    codes = _face_table(clip)
    if len(clip.frames) >= 1 << 16:
        raise RaccordError("synthetic clip has too many frames to index")
    rendered = []
    for idx, spec in enumerate(clip.frames):
        if spec.base_color[2] >= _INDEX_BLUE:
            raise RaccordError(f"base color {spec.base_color} collides with marker blues")
        frame = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
        frame[:, :] = spec.base_color
        for face in spec.faces:
            inside = (
                0 <= face.x0 < face.x1 <= FRAME_WIDTH and 0 <= face.y0 < face.y1 <= FRAME_HEIGHT
            )
            if not inside:
                raise RaccordError(f"face box ({face.x0},{face.y0},{face.x1},{face.y1}) escapes")
            code = codes[face.vector]
            frame[face.y0 : face.y1, face.x0 : face.x1] = (code & 0xFF, code >> 8, _FACE_BLUE)
        frame[0, 0] = (idx & 0xFF, idx >> 8, _INDEX_BLUE)
        rendered.append(frame)
    return rendered


class SyntheticVideoReader:
    """lint ``VideoReader`` over synthetic clip bytes."""

    def frames(self, video_bytes: bytes) -> Iterator[NDArray[np.uint8]]:
        """Rasterized frames in playback order."""
        yield from render_frames(decode_clip(video_bytes))

    def fps(self, video_bytes: bytes) -> float:
        """Clip fps."""
        return decode_clip(video_bytes).fps

    def frame_count(self, video_bytes: bytes) -> int:
        """Clip frame count."""
        return len(decode_clip(video_bytes).frames)


class SyntheticFaceDetector:
    """Clip-driven detector: frame-index marker → that frame's face boxes."""

    def __init__(self, clip: SyntheticClip) -> None:
        self._clip = clip

    def detect(self, frame: NDArray[np.uint8]) -> tuple[Box, ...]:
        """Boxes of the frame identified by its index marker."""
        marker = frame[0, 0]
        if int(marker[2]) != _INDEX_BLUE:
            raise RaccordError("frame carries no synthetic index marker")
        idx = int(marker[0]) + (int(marker[1]) << 8)
        faces = self._clip.frames[idx].faces
        boxes = [Box(f.x0, f.y0, f.x1, f.y1) for f in faces]
        return tuple(sorted(boxes, key=lambda b: (b.x0, b.y0)))


class SyntheticFaceEmbedder:
    """Clip-driven embedder: face-code marker → the painted identity vector."""

    def __init__(self, clip: SyntheticClip) -> None:
        self._by_code = {code: vector for vector, code in _face_table(clip).items()}

    @property
    def model_id(self) -> str:
        """Provenance identifier."""
        return "synthetic-face-v1"

    def embed(self, crop: NDArray[np.uint8]) -> NDArray[np.float32]:
        """Identity vector encoded by the crop's center marker."""
        center = crop[crop.shape[0] // 2, crop.shape[1] // 2]
        if int(center[2]) != _FACE_BLUE:
            raise RaccordError("crop center is not a synthetic face marker")
        code = int(center[0]) + (int(center[1]) << 8)
        return np.asarray(self._by_code[code], dtype=np.float32)


class SyntheticEmbedder:
    """World-side reference embedder for the synthetic pipeline.

    The ``identity`` kind embeds an image to the unit-hash of its bytes —
    the exact vector the fake backend paints for that reference blob, so
    canon and observation agree by construction. Other kinds are salted
    hash vectors (distinct spaces, like distinct real models).
    """

    def __init__(self, kind: EmbeddingKind) -> None:
        """One embedder per embedding kind."""
        self._kind: EmbeddingKind = kind

    @property
    def model_id(self) -> str:
        """Provenance identifier recorded alongside embeddings."""
        return f"synthetic-{self._kind}-v1"

    def embed_image(self, png_bytes: bytes) -> NDArray[np.float32]:
        """Deterministic embedding of one reference image."""
        if self._kind == "identity":
            return np.asarray(unit_hash_vector(png_bytes), dtype=np.float32)
        salted = f"{self._kind}:".encode() + png_bytes
        return np.asarray(unit_hash_vector(salted), dtype=np.float32)


def synthetic_embedders() -> dict[EmbeddingKind, Embedder]:
    """One synthetic embedder per kind, for ``WorldStore.compute_embeddings``."""
    return {kind: SyntheticEmbedder(kind) for kind in EMBEDDING_KINDS}


def tail_scorer_for(video_bytes: bytes, count: int = 8) -> TailStabilityScorer:
    """The M3 tail-stability scorer over a synthetic parent take.

    Encoded tail frames are built exactly like the fake backend's
    ``SyntheticFrameExtractor`` builds them (canonical one-frame clips), so
    ``chain_policy`` scores byte-identical keys.
    """
    clip = decode_clip(video_bytes)
    tail = clip.frames[-count:]
    pairs = [
        (
            encode_clip(SyntheticClip(fps=clip.fps, frames=(frame,))),
            render_frames(SyntheticClip(fps=clip.fps, frames=(frame,)))[0],
        )
        for frame in tail
    ]
    return TailStabilityScorer.from_tail(pairs)


class SyntheticVerifier:
    """Runs the M3 check suite over a synthetic take (orchestrate Verifier)."""

    def __init__(self, store: WorldStore) -> None:
        """Wire the verifier to the project store (canon, siblings, evidence)."""
        self._store = store

    def verify(self, video_bytes: bytes, contract: ContractView) -> Verdict:
        """Decode, rasterize, run identity + color checks, fuse a verdict."""
        clip = decode_clip(video_bytes)
        frames = render_frames(clip)
        index = StoreIndex(self._store)
        identity = IdentityCheck(
            SyntheticFaceDetector(clip),
            SyntheticFaceEmbedder(clip),
            evidence_store=self._store.blobs,
        )
        color = ColorLightingCheck(evidence_store=self._store.blobs)
        results = [
            *identity.run(frames, contract, index),
            *color.run(frames, contract, index),
        ]
        return VerdictEngine().fuse(results, contract)
