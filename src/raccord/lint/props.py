"""PropPresenceCheck: contract-obligated props detected (or not) per frame.

Serves ``prop_presence`` obligations of prop entity states (the prop is in
the shot's entity list, so it must be on screen) and ``prop_custody`` scene
obligations compiled from world rules (M5/M6). Each frame is scored 1.0
when it complies with the obligation — prop detected where it must appear,
prop absent where custody places it elsewhere, prop attached to its holder
inside a custody span — and 0.0 otherwise, so failing spans localize
exactly where a prop went missing, spawned, or changed hands, and the
diagnosis names the offending prop and span.

Custody obligation params (compiled from PropCustody rules, M6): ``label``
(detector query), ``present`` (``True`` inside the span, ``False`` outside
it in the span's scene), and — inside the span — ``holder`` (the holder's
detector query). Inside the span the prop, when visible, must sit adjacent
to its holder (a visible prop away from the holder, or with someone else,
is a custody fault); frames without the prop comply — required presence is
the ``prop_presence`` obligation's job. Outside the span any detection is
a spawned prop.
"""

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from raccord.core.errors import RaccordError
from raccord.core.ids import BlobRef
from raccord.lint.curves import DEFAULT_MIN_CONSECUTIVE, curve_score, failing_spans
from raccord.lint.evidence import annotate_frame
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

PROP_PRESENCE_CHECK_ID = "prop_presence"

PROP_CUSTODY_CHECK_ID = "prop_custody"


class PropPresenceCheck:
    """Per-prop presence/custody compliance over a take's frames."""

    check_id = PROP_PRESENCE_CHECK_ID
    needs = frozenset({PROP_PRESENCE_CHECK_ID, PROP_CUSTODY_CHECK_ID})

    def __init__(
        self,
        detector: ObjectDetector,
        *,
        min_consecutive: int = DEFAULT_MIN_CONSECUTIVE,
        evidence_store: BlobStore | None = None,
    ) -> None:
        """Wire the check to its detection model (I5).

        Args:
            detector: Open-vocabulary object detector port.
            min_consecutive: Frames out of compliance before a dip is a span.
            evidence_store: Blob store for annotated failing frames; omit to
                skip evidence rendering.
        """
        self._detector = detector
        self._min_consecutive = min_consecutive
        self._evidence_store = evidence_store

    def run(
        self,
        frames: Sequence[NDArray[np.uint8]],
        contract: ContractView,
        world: WorldIndex,
    ) -> tuple[CheckResult, ...]:
        """Judge prop presence and custody obligations; one result each.

        Raises:
            RaccordError: If ``frames`` is empty — a zero-frame take cannot
                be verified and must not silently pass or fail.
        """
        if not frames:
            raise RaccordError("cannot verify a take with no frames")
        presence = [
            obligation
            for obligation in contract.obligations
            if obligation.check_id == PROP_PRESENCE_CHECK_ID
            and obligation.subject_kind == "entity_state"
            and world.entity_kind(split_subject(obligation.subject_id)[0]) == "prop"
        ]
        custody = [
            obligation
            for obligation in contract.obligations
            if obligation.check_id == PROP_CUSTODY_CHECK_ID and obligation.subject_kind == "scene"
        ]
        if not presence and not custody:
            return ()

        results = [
            self._judge(obligation, frames, expected=True, name=subject_label(obligation))
            for obligation in presence
        ]
        results.extend(self._judge_custody(obligation, frames) for obligation in custody)
        return tuple(results)

    @staticmethod
    def _expected(obligation: ObligationView) -> bool:
        value = obligation.params.get("present", True)
        if not isinstance(value, bool):
            raise RaccordError(
                f"prop_custody obligation for scene {obligation.subject_id} carries a "
                "non-boolean 'present' param"
            )
        return value

    HOLDER_MARGIN = 4
    """Pixels a prop box may sit away from its holder's box and still count as held."""

    def _judge_custody(
        self, obligation: ObligationView, frames: Sequence[NDArray[np.uint8]]
    ) -> CheckResult:
        """Inside-span custody: the visible prop must be with its holder."""
        if not self._expected(obligation):
            return self._judge(obligation, frames, expected=False, name=detection_label(obligation))
        holder = obligation.params.get("holder")
        if not isinstance(holder, str) or not holder:
            raise RaccordError(
                f"prop_custody obligation for scene {obligation.subject_id} requires "
                "presence but names no holder — recompile the contract (M6)"
            )
        query = detection_label(obligation)
        curve = np.zeros(len(frames), dtype=np.float32)
        boxes: dict[int, Box] = {}
        for frame_idx, frame in enumerate(frames):
            detected = self._detector.detect(frame, (query,))
            if not detected:
                curve[frame_idx] = 1.0  # absent prop owes custody nothing here
                continue
            prop_box = max(detected, key=lambda box: box.area)
            boxes[frame_idx] = prop_box
            holder_boxes = self._detector.detect(frame, (holder,))
            held = any(self._adjacent(prop_box, box) for box in holder_boxes)
            curve[frame_idx] = 1.0 if held else 0.0
        spans = failing_spans(curve, obligation.threshold, self._min_consecutive)
        if spans:
            start, end = spans[0]
            diagnosis = f"prop {query} away from holder {holder} from frame {start} to {end}"
        else:
            diagnosis = f"custody respected for {query}"
        return CheckResult(
            check_id=obligation.check_id,
            subject_id=obligation.subject_id,
            per_frame=curve,
            score=curve_score(curve),
            failing_spans=spans,
            diagnosis=diagnosis,
            evidence=self._evidence(spans, frames, boxes, expected=False),
        )

    @classmethod
    def _adjacent(cls, a: Box, b: Box) -> bool:
        margin = cls.HOLDER_MARGIN
        return (
            a.x0 - margin < b.x1
            and b.x0 - margin < a.x1
            and a.y0 - margin < b.y1
            and b.y0 - margin < a.y1
        )

    def _judge(
        self,
        obligation: ObligationView,
        frames: Sequence[NDArray[np.uint8]],
        *,
        expected: bool,
        name: str,
    ) -> CheckResult:
        query = detection_label(obligation)
        curve = np.zeros(len(frames), dtype=np.float32)
        boxes: dict[int, Box] = {}
        for frame_idx, frame in enumerate(frames):
            detected = self._detector.detect(frame, (query,))
            if detected:
                boxes[frame_idx] = max(detected, key=lambda box: box.area)
            curve[frame_idx] = 1.0 if bool(detected) == expected else 0.0
        if expected and not boxes:
            return CheckResult(
                check_id=obligation.check_id,
                subject_id=obligation.subject_id,
                per_frame=curve,
                score=0.0,
                failing_spans=((0, len(frames)),),
                diagnosis=f"missing prop {name}: never detected in {len(frames)} frames",
            )
        spans = failing_spans(curve, obligation.threshold, self._min_consecutive)
        if spans:
            start, end = spans[0]
            fault = "missing prop" if expected else "spawned prop"
            diagnosis = f"{fault} {name} from frame {start} to {end}"
        elif expected:
            diagnosis = f"prop present for {name}"
        else:
            diagnosis = f"custody respected for {name}"
        return CheckResult(
            check_id=obligation.check_id,
            subject_id=obligation.subject_id,
            per_frame=curve,
            score=curve_score(curve),
            failing_spans=spans,
            diagnosis=diagnosis,
            evidence=self._evidence(spans, frames, boxes, expected),
        )

    def _evidence(
        self,
        spans: Sequence[tuple[int, int]],
        frames: Sequence[NDArray[np.uint8]],
        boxes: dict[int, Box],
        expected: bool,
    ) -> dict[int, BlobRef]:
        if self._evidence_store is None or not spans:
            return {}
        evidence = {}
        for start, end in spans:
            frame_idx = start
            outline: list[Box] = []
            if not expected:
                frame_idx = next((idx for idx in range(start, end) if idx in boxes), start)
                if frame_idx in boxes:
                    outline = [boxes[frame_idx]]
            png = annotate_frame(frames[frame_idx], outline)
            evidence[frame_idx] = self._evidence_store.put(png)
        return evidence
