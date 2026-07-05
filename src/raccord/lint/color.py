"""ColorLightingCheck: frame color features vs location canon and siblings.

Serves ``color`` obligations for location entity states, pure numpy (I5:
no ML). Every frame's color features (channel histograms + gray-world white
point) are compared against (a) the location state's canonical
``color_signature`` embedding and (b) the running mean of passing sibling
takes in the same scene (persisted verdict summaries, queried via the
world). The per-frame curve is the minimum of the two similarities — a
tonal jump relative to EITHER reference flags, which catches both drift
from canon and drift from what the scene actually looks like so far.
"""

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from raccord.core.errors import RaccordError
from raccord.core.ids import BlobRef
from raccord.lint.curves import DEFAULT_MIN_CONSECUTIVE, curve_score, failing_spans
from raccord.lint.evidence import annotate_frame
from raccord.lint.features import color_features, color_similarity
from raccord.lint.models import (
    CheckResult,
    ContractView,
    WorldIndex,
    split_subject,
    subject_label,
)
from raccord.world.blobstore import BlobStore

COLOR_CHECK_ID = "color"


class ColorLightingCheck:
    """Per-location tonal consistency over a take's frames."""

    check_id = COLOR_CHECK_ID
    needs = frozenset({COLOR_CHECK_ID})

    def __init__(
        self,
        *,
        min_consecutive: int = DEFAULT_MIN_CONSECUTIVE,
        evidence_store: BlobStore | None = None,
    ) -> None:
        """Configure span detection and optional evidence rendering."""
        self._min_consecutive = min_consecutive
        self._evidence_store = evidence_store

    def run(
        self,
        frames: Sequence[NDArray[np.uint8]],
        contract: ContractView,
        world: WorldIndex,
    ) -> tuple[CheckResult, ...]:
        """Judge color obligations of location states; one result each.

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
            and world.entity_kind(split_subject(obligation.subject_id)[0]) == "location"
        ]
        if not served:
            return ()

        features = [color_features(frame) for frame in frames]
        summary = np.stack(features).mean(axis=0).astype(np.float32)
        siblings = world.sibling_color_stats(contract.story_pos.scene, contract.shot_id)

        results = []
        for obligation in served:
            label = subject_label(obligation)
            canonical = np.asarray(
                world.canonical_vector(split_subject(obligation.subject_id)[1], "color_signature"),
                dtype=np.float32,
            )
            canon_curve = np.asarray(
                [color_similarity(f, canonical) for f in features], dtype=np.float32
            )
            if siblings is None:
                sibling_curve = None
                curve = canon_curve
            else:
                sibling_curve = np.asarray(
                    [color_similarity(f, siblings.mean) for f in features], dtype=np.float32
                )
                curve = np.minimum(canon_curve, sibling_curve)
            spans = failing_spans(curve, obligation.threshold, self._min_consecutive)
            if spans:
                # name the reference that actually drives the first span,
                # compared over the span's frames rather than the whole clip
                start, end = spans[0]
                worst_reference = "location canon"
                if sibling_curve is not None and float(sibling_curve[start:end].mean()) < float(
                    canon_curve[start:end].mean()
                ):
                    worst_reference = "scene siblings"
                diagnosis = f"color shift for {label} from frame {start} (vs {worst_reference})"
            else:
                diagnosis = f"color consistent with {label}"
            results.append(
                CheckResult(
                    check_id=self.check_id,
                    subject_id=obligation.subject_id,
                    per_frame=curve,
                    score=curve_score(curve),
                    failing_spans=spans,
                    diagnosis=diagnosis,
                    evidence=self._evidence(spans, frames),
                    summary=summary,
                )
            )
        return tuple(results)

    def _evidence(
        self,
        spans: Sequence[tuple[int, int]],
        frames: Sequence[NDArray[np.uint8]],
    ) -> dict[int, BlobRef]:
        if self._evidence_store is None or not spans:
            return {}
        return {
            start: self._evidence_store.put(annotate_frame(frames[start], [])) for start, _ in spans
        }
