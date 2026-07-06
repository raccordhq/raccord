"""AppearanceStyleCheck: subject-crop and full-frame embeddings vs canon.

Serves ``appearance`` obligations of character and prop entity states and
``style`` obligations of style entities (M5). Subjects are located per frame
by querying the :class:`~raccord.lint.ports.ObjectDetector` with the
obligation's compiled ``label`` param; each crop is embedded through the
world ``Embedder`` port and compared to the state's canonical ``appearance``
vector — catching wardrobe mutation on characters and prop re-skins. For the
style lock, whole frames are embedded against the style state's appearance
vector — catching style wobble.

A contracted subject that never materializes scores 0.0 over the whole clip
(a continuity failure, mirroring IdentityCheck); frames where a subject is
merely undetected stay ``NaN`` — absence is the presence check's concern.
Subjects with no stored ``appearance`` canon (e.g. a prop that never got a
reference pack) are not served — their obligations surface as ``unchecked``
rather than failing a take the world has no canon to judge against.
"""

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from raccord.core.errors import NotFoundError, RaccordError
from raccord.core.ids import BlobRef
from raccord.lint.curves import DEFAULT_MIN_CONSECUTIVE, curve_score, failing_spans
from raccord.lint.evidence import annotate_frame, encode_png
from raccord.lint.models import (
    Box,
    CheckResult,
    ContractView,
    ObligationView,
    WorldIndex,
    detection_label,
    split_subject,
    subject_label,
)
from raccord.lint.ports import ObjectDetector
from raccord.world.blobstore import BlobStore
from raccord.world.ports import Embedder

APPEARANCE_CHECK_ID = "appearance"

STYLE_CHECK_ID = "style"


def _cosine(a: NDArray[np.float32], b: NDArray[np.float32]) -> float:
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denominator == 0.0:
        return 0.0
    return float(a @ b) / denominator


class AppearanceStyleCheck:
    """Per-subject appearance drift and frame-wide style wobble vs canon."""

    check_id = APPEARANCE_CHECK_ID
    needs = frozenset({APPEARANCE_CHECK_ID, STYLE_CHECK_ID})

    def __init__(
        self,
        detector: ObjectDetector,
        embedder: Embedder,
        *,
        min_consecutive: int = DEFAULT_MIN_CONSECUTIVE,
        evidence_store: BlobStore | None = None,
    ) -> None:
        """Wire the check to its detection and embedding models (I5).

        Args:
            detector: Open-vocabulary object detector port (subject crops).
            embedder: World embedder port; must be the model that computed
                the entity/style ``appearance`` embeddings, so crops and
                canon live in one space.
            min_consecutive: Frames below threshold before a dip is a span.
            evidence_store: Blob store for annotated failing frames; omit to
                skip evidence rendering.
        """
        self._detector = detector
        self._embedder = embedder
        self._min_consecutive = min_consecutive
        self._evidence_store = evidence_store

    def run(
        self,
        frames: Sequence[NDArray[np.uint8]],
        contract: ContractView,
        world: WorldIndex,
    ) -> tuple[CheckResult, ...]:
        """Judge appearance and style obligations; one result each.

        Raises:
            RaccordError: If ``frames`` is empty — a zero-frame take cannot
                be verified and must not silently pass or fail.
        """
        if not frames:
            raise RaccordError("cannot verify a take with no frames")
        appearance = [
            obligation
            for obligation in contract.obligations
            if obligation.check_id == APPEARANCE_CHECK_ID
            and obligation.subject_kind == "entity_state"
            and world.entity_kind(split_subject(obligation.subject_id)[0]) in ("character", "prop")
            and self._has_canon(obligation, world)
        ]
        style = [
            obligation
            for obligation in contract.obligations
            if obligation.check_id == STYLE_CHECK_ID
            and obligation.subject_kind == "style"
            and self._has_canon(obligation, world)
        ]
        if not appearance and not style:
            return ()

        results = [self._judge_subject(obligation, frames, world) for obligation in appearance]
        results.extend(self._judge_style(obligation, frames, world) for obligation in style)
        return tuple(results)

    @staticmethod
    def _has_canon(obligation: ObligationView, world: WorldIndex) -> bool:
        """Whether the subject has an appearance canon to judge against.

        A stale canon still raises (sync invariant); a missing one makes the
        obligation un-servable, surfacing as ``unchecked``.
        """
        try:
            world.canonical_vector(split_subject(obligation.subject_id)[1], "appearance")
        except NotFoundError:
            return False
        return True

    def _canon(self, obligation: ObligationView, world: WorldIndex) -> NDArray[np.float32]:
        state_id = split_subject(obligation.subject_id)[1]
        return np.asarray(world.canonical_vector(state_id, "appearance"), dtype=np.float32)

    def _judge_subject(
        self,
        obligation: ObligationView,
        frames: Sequence[NDArray[np.uint8]],
        world: WorldIndex,
    ) -> CheckResult:
        label = subject_label(obligation)
        canonical = self._canon(obligation, world)
        query = detection_label(obligation)
        curve = np.full(len(frames), np.nan, dtype=np.float32)
        boxes: dict[int, Box] = {}
        for frame_idx, frame in enumerate(frames):
            detected = self._detector.detect(frame, (query,))
            if not detected:
                continue
            primary = max(detected, key=lambda box: box.area)
            boxes[frame_idx] = primary
            crop = frame[primary.y0 : primary.y1, primary.x0 : primary.x1]
            vector = np.asarray(self._embedder.embed_image(encode_png(crop)), dtype=np.float32)
            curve[frame_idx] = _cosine(canonical, vector)
        if not boxes:
            return CheckResult(
                check_id=APPEARANCE_CHECK_ID,
                subject_id=obligation.subject_id,
                per_frame=curve,
                score=0.0,
                failing_spans=((0, len(frames)),),
                diagnosis=f"{label} never detected in {len(frames)} frames",
            )
        spans = failing_spans(curve, obligation.threshold, self._min_consecutive)
        if spans:
            diagnosis = f"appearance drift for {label} from frame {spans[0][0]}"
        else:
            diagnosis = f"appearance stable for {label}"
        return CheckResult(
            check_id=APPEARANCE_CHECK_ID,
            subject_id=obligation.subject_id,
            per_frame=curve,
            score=curve_score(curve),
            failing_spans=spans,
            diagnosis=diagnosis,
            evidence=self._evidence(spans, frames, boxes),
        )

    def _judge_style(
        self,
        obligation: ObligationView,
        frames: Sequence[NDArray[np.uint8]],
        world: WorldIndex,
    ) -> CheckResult:
        label = subject_label(obligation)
        canonical = self._canon(obligation, world)
        curve = np.asarray(
            [
                _cosine(
                    canonical,
                    np.asarray(self._embedder.embed_image(encode_png(frame)), dtype=np.float32),
                )
                for frame in frames
            ],
            dtype=np.float32,
        )
        spans = failing_spans(curve, obligation.threshold, self._min_consecutive)
        if spans:
            diagnosis = f"style wobble vs {label} from frame {spans[0][0]}"
        else:
            diagnosis = f"style consistent with {label}"
        return CheckResult(
            check_id=STYLE_CHECK_ID,
            subject_id=obligation.subject_id,
            per_frame=curve,
            score=curve_score(curve),
            failing_spans=spans,
            diagnosis=diagnosis,
            evidence=self._evidence(spans, frames, {}),
        )

    def _evidence(
        self,
        spans: Sequence[tuple[int, int]],
        frames: Sequence[NDArray[np.uint8]],
        boxes: dict[int, Box],
    ) -> dict[int, BlobRef]:
        if self._evidence_store is None or not spans:
            return {}
        evidence = {}
        for start, end in spans:
            frame_idx = next((idx for idx in range(start, end) if idx in boxes), start)
            outline = [boxes[frame_idx]] if frame_idx in boxes else []
            png = annotate_frame(frames[frame_idx], outline)
            evidence[frame_idx] = self._evidence_store.put(png)
        return evidence
