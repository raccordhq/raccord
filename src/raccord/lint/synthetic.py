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

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from io import BytesIO

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from raccord.core.clips import SyntheticClip, decode_clip, encode_clip, unit_hash_vector
from raccord.core.errors import RaccordError
from raccord.core.ids import BlobRef
from raccord.core.storypos import StoryPos
from raccord.lint.appearance import APPEARANCE_CHECK_ID, STYLE_CHECK_ID, AppearanceStyleCheck
from raccord.lint.color import ColorLightingCheck
from raccord.lint.identity import IdentityCheck
from raccord.lint.index import StoreIndex
from raccord.lint.models import (
    Box,
    ContractView,
    ObligationView,
    Verdict,
    split_subject,
)
from raccord.lint.props import PROP_PRESENCE_CHECK_ID, PropPresenceCheck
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


class SyntheticObjectDetector:
    """Clip-driven object detector: painted identity vectors → labels (M5).

    A face rectangle "matches" a query label when its painted identity
    vector is exactly one the label's reference pack would paint — the
    synthetic analogue of an open-vocabulary detector recognizing a subject
    it was shown pictures of. Labels with no known pack never match.
    """

    def __init__(
        self,
        clip: SyntheticClip,
        expected_by_label: Mapping[str, frozenset[tuple[float, ...]]],
    ) -> None:
        """Wire the detector to the clip and the per-label expected vectors."""
        self._clip = clip
        self._expected = expected_by_label

    def detect(self, frame: NDArray[np.uint8], labels: Sequence[str]) -> tuple[Box, ...]:
        """Boxes whose painted identity belongs to a queried label's pack.

        Raises:
            RaccordError: If the frame carries no synthetic index marker.
        """
        marker = frame[0, 0]
        if int(marker[2]) != _INDEX_BLUE:
            raise RaccordError("frame carries no synthetic index marker")
        idx = int(marker[0]) + (int(marker[1]) << 8)
        wanted: set[tuple[float, ...]] = set()
        for label in labels:
            wanted.update(self._expected.get(label, frozenset()))
        boxes = [
            Box(f.x0, f.y0, f.x1, f.y1) for f in self._clip.frames[idx].faces if f.vector in wanted
        ]
        return tuple(sorted(boxes, key=lambda b: (b.x0, b.y0)))


class SyntheticAppearanceEmbedder:
    """Clip-driven appearance embedder: crop marker → painted appearance (M5).

    World-side counterpart: ``SyntheticEmbedder("appearance")`` — the fake
    backend paints each subject's appearance as the same salted unit-hash of
    its reference blob, so canon and observation agree by construction.
    """

    def __init__(self, clip: SyntheticClip) -> None:
        """Index painted appearance vectors by the clip's face codes."""
        codes = _face_table(clip)
        by_code: dict[int, tuple[float, ...]] = {}
        for frame in clip.frames:
            for face in frame.faces:
                by_code.setdefault(codes[face.vector], face.appearance)
        self._by_code = by_code

    @property
    def model_id(self) -> str:
        """Provenance identifier."""
        return "synthetic-appearance-v1"

    def embed_image(self, png_bytes: bytes) -> NDArray[np.float32]:
        """Appearance vector encoded by the crop's corner marker.

        Raises:
            RaccordError: If the bytes are not a synthetic subject crop (the
                synthetic pipeline serves no full-frame style embeddings).
        """
        array = np.asarray(Image.open(BytesIO(png_bytes)).convert("RGB"), dtype=np.uint8)
        corner = array[0, 0]
        if int(corner[2]) != _FACE_BLUE:
            raise RaccordError("bytes are not a synthetic subject crop")
        code = int(corner[0]) + (int(corner[1]) << 8)
        appearance = self._by_code.get(code, ())
        if not appearance:
            raise RaccordError("subject crop carries no painted appearance vector")
        return np.asarray(appearance, dtype=np.float32)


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


@dataclass(frozen=True, slots=True)
class _FilteredContract:
    """A ContractView with a subset of obligations (structural, in-layer)."""

    shot_id: str
    story_pos: StoryPos
    obligations: tuple[ObligationView, ...]


class SyntheticVerifier:
    """Runs the check suite over a synthetic take (orchestrate Verifier).

    M5: appearance and prop presence/custody run alongside identity and
    color. Style obligations stay unchecked here — the synthetic pipeline
    paints no frame-wide look to embed (fixture-driven lint tests cover the
    style path); the appearance check therefore sees a style-filtered view
    of the contract while the verdict still fuses against the full one.
    """

    def __init__(self, store: WorldStore) -> None:
        """Wire the verifier to the project store (canon, siblings, evidence)."""
        self._store = store

    def verify(self, video_bytes: bytes, contract: ContractView) -> Verdict:
        """Decode, rasterize, run the check suite, fuse a verdict."""
        clip = decode_clip(video_bytes)
        frames = render_frames(clip)
        index = StoreIndex(self._store)
        identity = IdentityCheck(
            SyntheticFaceDetector(clip),
            SyntheticFaceEmbedder(clip),
            evidence_store=self._store.blobs,
        )
        color = ColorLightingCheck(evidence_store=self._store.blobs)
        expected = self._expected_vectors(contract)
        detector = SyntheticObjectDetector(clip, expected)
        appearance = AppearanceStyleCheck(
            detector,
            SyntheticAppearanceEmbedder(clip),
            evidence_store=self._store.blobs,
        )
        props = PropPresenceCheck(detector, evidence_store=self._store.blobs)
        servable = _FilteredContract(
            shot_id=contract.shot_id,
            story_pos=contract.story_pos,
            obligations=tuple(
                obligation
                for obligation in contract.obligations
                if obligation.check_id != STYLE_CHECK_ID
                and not self._unpaintable(obligation, expected)
            ),
        )
        results = [
            *identity.run(frames, contract, index),
            *color.run(frames, contract, index),
            *appearance.run(frames, servable, index),
            *props.run(frames, servable, index),
        ]
        return VerdictEngine().fuse(results, contract)

    @staticmethod
    def _unpaintable(
        obligation: ObligationView, expected: Mapping[str, frozenset[tuple[float, ...]]]
    ) -> bool:
        """Presence obligations of subjects the fake backend never paints.

        A prop without a reference pack cannot appear in a synthetic clip at
        all — judging it missing would blame the take for a world gap, so
        the obligation surfaces as ``unchecked`` instead.
        """
        if obligation.check_id != PROP_PRESENCE_CHECK_ID:
            return False
        label = obligation.params.get("label")
        return not isinstance(label, str) or not expected.get(label)

    def _expected_vectors(self, contract: ContractView) -> dict[str, frozenset[tuple[float, ...]]]:
        """Per-label identity vectors a subject's reference pack paints.

        Labels compiled into appearance/presence obligations map to the
        subject state's reference blobs, hashed exactly like the fake
        backend paints faces. Custody labels with no obligated state (a
        prop banished from the scene) map to nothing and never match.
        """
        snapshot = self._store.world().at(contract.story_pos)
        states = {state.state_id: state for entity in snapshot.entities for state in entity.states}
        expected: dict[str, frozenset[tuple[float, ...]]] = {}
        for obligation in contract.obligations:
            if obligation.check_id not in (APPEARANCE_CHECK_ID, PROP_PRESENCE_CHECK_ID):
                continue
            if obligation.subject_kind != "entity_state":
                continue
            label = obligation.params.get("label")
            if not isinstance(label, str):
                continue
            state = states.get(split_subject(obligation.subject_id)[1])
            if state is None:
                continue
            vectors = frozenset(
                unit_hash_vector(self._store.blobs.get(BlobRef(ref.blob_ref)))
                for ref in state.references
            )
            expected[label] = vectors
        return expected
