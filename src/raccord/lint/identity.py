"""IdentityCheck: face detect → track → embed → assign → drift curves.

Serves ``identity`` obligations for character entity states. Faces are
detected per frame, associated into tracks by greedy IoU, embedded, and
tracks are assigned to contracted characters by best mean cosine similarity
to their canonical identity vectors. Each character's drift curve is the
per-frame similarity of its assigned track; a failing span is a run below
the obligation threshold lasting at least ``min_consecutive`` frames.

A contracted character with no assignable track scores 0.0 over the whole
clip — a never-materialized character is a continuity failure, not wobble.
Frames where the assigned track has no detection stay ``NaN`` (absence is a
presence-check concern, M4+; it neither fails nor passes here).
"""

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from raccord.core.errors import RaccordError
from raccord.core.ids import BlobRef
from raccord.lint.curves import DEFAULT_MIN_CONSECUTIVE, curve_score, failing_spans
from raccord.lint.evidence import annotate_frame
from raccord.lint.models import (
    CheckResult,
    ContractView,
    ObligationView,
    WorldIndex,
    split_subject,
    subject_label,
)
from raccord.lint.ports import FaceDetector, FaceEmbedder
from raccord.lint.tracking import DEFAULT_IOU_THRESHOLD, Track, track_boxes
from raccord.world.blobstore import BlobStore

IDENTITY_CHECK_ID = "identity"


def _cosine(a: NDArray[np.float32], b: NDArray[np.float32]) -> float:
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denominator == 0.0:
        return 0.0
    return float(a @ b) / denominator


class IdentityCheck:
    """Per-character identity drift against canonical identity vectors."""

    check_id = IDENTITY_CHECK_ID
    needs = frozenset({IDENTITY_CHECK_ID})

    def __init__(
        self,
        detector: FaceDetector,
        embedder: FaceEmbedder,
        *,
        min_consecutive: int = DEFAULT_MIN_CONSECUTIVE,
        iou_threshold: float = DEFAULT_IOU_THRESHOLD,
        evidence_store: BlobStore | None = None,
    ) -> None:
        """Wire the check to its face models (fakes in tests, I5).

        Args:
            detector: Face detector port.
            embedder: Face identity embedder port.
            min_consecutive: Frames below threshold before a dip is a span.
            iou_threshold: Track association threshold.
            evidence_store: Blob store for annotated failing frames; omit to
                skip evidence rendering.
        """
        self._detector = detector
        self._embedder = embedder
        self._min_consecutive = min_consecutive
        self._iou_threshold = iou_threshold
        self._evidence_store = evidence_store

    def run(
        self,
        frames: Sequence[NDArray[np.uint8]],
        contract: ContractView,
        world: WorldIndex,
    ) -> tuple[CheckResult, ...]:
        """Judge identity obligations of character states; one result each.

        Raises:
            RaccordError: If ``frames`` is empty — a zero-frame take cannot
                be verified and must not silently pass or fail.
        """
        if not frames:
            raise RaccordError("cannot verify a take with no frames")
        served = [
            obligation
            for obligation in contract.obligations
            if obligation.check_id == self.check_id
            and obligation.subject_kind == "entity_state"
            and world.entity_kind(split_subject(obligation.subject_id)[0]) == "character"
        ]
        if not served:
            return ()

        detections = [self._detector.detect(frame) for frame in frames]
        tracks = track_boxes(detections, self._iou_threshold)
        embeddings = {
            track.track_id: {
                frame_idx: np.asarray(
                    self._embedder.embed(frames[frame_idx][box.y0 : box.y1, box.x0 : box.x1]),
                    dtype=np.float32,
                )
                for frame_idx, box in sorted(track.boxes.items())
            }
            for track in tracks
        }
        canon = {
            obligation.subject_id: np.asarray(
                world.canonical_vector(split_subject(obligation.subject_id)[1], "identity"),
                dtype=np.float32,
            )
            for obligation in served
        }

        assigned = self._assign(served, tracks, embeddings, canon)
        by_id = {track.track_id: track for track in tracks}
        results = []
        for obligation in served:
            track_id = assigned.get(obligation.subject_id)
            track = by_id[track_id] if track_id is not None else None
            results.append(
                self._judge(obligation, track, embeddings, canon[obligation.subject_id], frames)
            )
        return tuple(results)

    def _assign(
        self,
        served: Sequence[ObligationView],
        tracks: Sequence[Track],
        embeddings: dict[int, dict[int, NDArray[np.float32]]],
        canon: dict[str, NDArray[np.float32]],
    ) -> dict[str, int]:
        """Greedy best-mean-similarity assignment: track ↔ subject, 1:1."""
        candidates = []
        for obligation in served:
            canonical = canon[obligation.subject_id]
            for track in tracks:
                similarities = [
                    _cosine(canonical, vector) for vector in embeddings[track.track_id].values()
                ]
                mean = float(np.mean(similarities))
                candidates.append((-mean, obligation.subject_id, track.track_id))
        assigned: dict[str, int] = {}
        used_tracks: set[int] = set()
        for negative_mean, subject_id, track_id in sorted(candidates):
            del negative_mean
            if subject_id in assigned or track_id in used_tracks:
                continue
            assigned[subject_id] = track_id
            used_tracks.add(track_id)
        return assigned

    def _judge(
        self,
        obligation: ObligationView,
        track: Track | None,
        embeddings: dict[int, dict[int, NDArray[np.float32]]],
        canonical: NDArray[np.float32],
        frames: Sequence[NDArray[np.uint8]],
    ) -> CheckResult:
        label = subject_label(obligation)
        curve = np.full(len(frames), np.nan, dtype=np.float32)
        if track is None:
            return CheckResult(
                check_id=self.check_id,
                subject_id=obligation.subject_id,
                per_frame=curve,
                score=0.0,
                failing_spans=((0, len(frames)),),
                diagnosis=f"{label} never detected in {len(frames)} frames",
            )
        for frame_idx, vector in embeddings[track.track_id].items():
            curve[frame_idx] = _cosine(canonical, vector)
        spans = failing_spans(curve, obligation.threshold, self._min_consecutive)
        evidence = self._evidence(track, spans, frames)
        if spans:
            diagnosis = f"identity drift for {label} from frame {spans[0][0]}"
        else:
            diagnosis = f"identity stable for {label}"
        return CheckResult(
            check_id=self.check_id,
            subject_id=obligation.subject_id,
            per_frame=curve,
            score=curve_score(curve),
            failing_spans=spans,
            diagnosis=diagnosis,
            evidence=evidence,
        )

    def _evidence(
        self,
        track: Track,
        spans: Sequence[tuple[int, int]],
        frames: Sequence[NDArray[np.uint8]],
    ) -> dict[int, BlobRef]:
        if self._evidence_store is None or not spans:
            return {}
        evidence = {}
        for start, end in spans:
            frame_idx = next((idx for idx in range(start, end) if idx in track.boxes), start)
            boxes = [track.boxes[frame_idx]] if frame_idx in track.boxes else []
            png = annotate_frame(frames[frame_idx], boxes)
            evidence[frame_idx] = self._evidence_store.put(png)
        return evidence
