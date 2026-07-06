"""GeometryScreenGrammarCheck: axis of action, eyelines, gross layout (M6).

Serves ``axis_of_action`` scene obligations (compiled from AxisOfAction
rules) and ``geometry`` obligations of location entity states. Subjects are
located with the open-vocabulary detector (exactly like the appearance
check), their facing comes from the pose port, gross layout from the depth
port (I5: all three are Protocols with deterministic Fakes in tests).

Axis semantics: the reference orientation — per subject label, which screen
side it holds and which way it faces — comes either from the rule's
declared pair (``entity_a`` screen-left facing right, ``entity_b``
screen-right facing left; the canonical convention documented on
``LineBetween``) or from the scene's frozen axis, established by the first
PASSING take and persisted on the scene row by the verdict persister. A
frame contradicting the reference scores 0.0, failing spans localize the
crossing, and the diagnosis names the reference ("axis established by take
t-91c2 in 4.1"). While an established-anchor scene has no frozen axis yet,
compliance is vacuous — nothing exists to cross — and the take's own
orientation rides in ``CheckResult.observations`` so a passing verdict can
freeze it.

Eyeline (declared pairs): a single of one pair subject is judged by the
same reference facing; when a sibling passing take shows the counterpart
facing the same way, the diagnosis names that take.

Gross layout: each frame's depth map reduces to a centered, normalized
signature; the score curve is the (clamped) cosine against the mean
signature of passing sibling takes of the same location state. The first
take records its signature and passes vacuously.

Takes in which no watched subject (or no depth signal) ever appears emit no
result — the obligation surfaces as ``unchecked``, never as a false fail: a
cutaway owes the scene axis nothing.
"""

from collections import Counter
from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray
from pydantic import JsonValue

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
    split_subject,
    subject_label,
)
from raccord.lint.ports import DepthEstimator, ObjectDetector, PoseEstimator
from raccord.world.blobstore import BlobStore

AXIS_CHECK_ID = "axis_of_action"

GEOMETRY_CHECK_ID = "geometry"

_SIGNATURE_EPS = 1e-6

Orientation = tuple[str, str]
"""A subject's (screen side, facing direction) — both ``"left"``/``"right"``."""


class GeometryScreenGrammarCheck:
    """Axis-of-action, eyeline, and gross-layout continuity over a take."""

    check_id = GEOMETRY_CHECK_ID
    needs = frozenset({GEOMETRY_CHECK_ID, AXIS_CHECK_ID})

    def __init__(
        self,
        detector: ObjectDetector,
        pose_estimator: PoseEstimator,
        depth_estimator: DepthEstimator,
        *,
        min_consecutive: int = DEFAULT_MIN_CONSECUTIVE,
        evidence_store: BlobStore | None = None,
    ) -> None:
        """Wire the check to its vision models (Fakes in tests, I5).

        Args:
            detector: Open-vocabulary detector locating subjects by label.
            pose_estimator: Pose port yielding a subject's facing vector.
            depth_estimator: Monocular depth port for layout signatures.
            min_consecutive: Frames out of compliance before a dip is a span.
            evidence_store: Blob store for annotated failing frames; omit to
                skip evidence rendering.
        """
        self._detector = detector
        self._pose = pose_estimator
        self._depth = depth_estimator
        self._min_consecutive = min_consecutive
        self._evidence_store = evidence_store

    def run(
        self,
        frames: Sequence[NDArray[np.uint8]],
        contract: ContractView,
        world: WorldIndex,
    ) -> tuple[CheckResult, ...]:
        """Judge axis and layout obligations; unobservable ones stay unserved.

        Raises:
            RaccordError: If ``frames`` is empty — a zero-frame take cannot
                be verified and must not silently pass or fail.
        """
        if not frames:
            raise RaccordError("cannot verify a take with no frames")
        results: list[CheckResult] = []
        for obligation in contract.obligations:
            if obligation.check_id == AXIS_CHECK_ID and obligation.subject_kind == "scene":
                result = self._judge_axis(obligation, frames, contract, world)
            elif (
                obligation.check_id == GEOMETRY_CHECK_ID
                and obligation.subject_kind == "entity_state"
                and world.entity_kind(split_subject(obligation.subject_id)[0]) == "location"
            ):
                result = self._judge_layout(obligation, frames, contract, world)
            else:
                continue
            if result is not None:
                results.append(result)
        return tuple(results)

    # -- axis of action + eyelines --------------------------------------------

    def _judge_axis(
        self,
        obligation: ObligationView,
        frames: Sequence[NDArray[np.uint8]],
        contract: ContractView,
        world: WorldIndex,
    ) -> CheckResult | None:
        mode = obligation.params.get("mode")
        scene = contract.story_pos.scene
        rule_id = obligation.subject_id.partition(":")[2] or obligation.subject_id
        expected: dict[str, Orientation] | None
        if mode == "line_between":
            pair = self._declared_pair(obligation)
            watched = list(pair)
            expected = {pair[0]: ("left", "right"), pair[1]: ("right", "left")}
            reference = f"axis declared by rule {rule_id}"
        elif mode == "established_by_first_pass":
            frozen = world.scene_axis(scene)
            expected = _frozen_orientations(frozen) if frozen is not None else None
            if expected is not None and frozen is not None:
                watched = sorted(expected)
                reference = (
                    f"axis established by take {frozen.get('take_id')} in {frozen.get('story_pos')}"
                )
            else:
                expected = None
                watched = _character_labels(contract, world)
                reference = f"axis unestablished for scene {scene}"
        else:
            raise RaccordError(
                f"axis obligation for {obligation.subject_id} carries unknown mode {mode!r}"
            )

        observed, boxes = self._observe(frames, watched)
        if not observed:
            return None  # no axis subject on screen: unchecked, never a fail

        curve = np.full(len(frames), np.nan, dtype=np.float32)
        for idx in range(len(frames)):
            if expected is None:
                curve[idx] = 1.0  # vacuous: nothing established to cross yet
                continue
            values = []
            for label, orientation in expected.items():
                seen = observed.get(label, {}).get(idx)
                if seen is not None:
                    values.append(1.0 if seen == orientation else 0.0)
            if values:
                curve[idx] = min(values)

        spans = failing_spans(curve, obligation.threshold, self._min_consecutive)
        dominant = {
            label: series_dominant
            for label, series in observed.items()
            if (series_dominant := _dominant(series)) is not None
        }
        observations: dict[str, JsonValue] = {
            "mode": str(mode),
            "subjects": {
                label: {"side": side, "facing": facing}
                for label, (side, facing) in sorted(dominant.items())
            },
        }
        if spans:
            diagnosis = f"axis crossed in {contract.story_pos} vs {reference}"
            eyeline = self._eyeline_note(obligation, dominant, expected, scene, contract, world)
            if eyeline:
                diagnosis += f"; {eyeline}"
            diagnosis += f" from frame {spans[0][0]}"
        elif expected is None:
            diagnosis = f"{reference}; this take's orientation may establish it"
        else:
            diagnosis = f"axis held vs {reference}"
        return CheckResult(
            check_id=AXIS_CHECK_ID,
            subject_id=obligation.subject_id,
            per_frame=curve,
            score=curve_score(curve),
            failing_spans=spans,
            diagnosis=diagnosis,
            evidence=self._axis_evidence(spans, frames, boxes),
            observations=observations,
        )

    @staticmethod
    def _declared_pair(obligation: ObligationView) -> tuple[str, str]:
        entity_a = obligation.params.get("entity_a")
        entity_b = obligation.params.get("entity_b")
        if not isinstance(entity_a, str) or not isinstance(entity_b, str):
            raise RaccordError(
                f"declared axis obligation for {obligation.subject_id} names no subject pair"
            )
        return entity_a, entity_b

    def _observe(
        self, frames: Sequence[NDArray[np.uint8]], watched: Sequence[str]
    ) -> tuple[dict[str, dict[int, Orientation | None]], dict[tuple[int, str], Box]]:
        """Per label, per frame: (side, facing) where the subject is visible."""
        observed: dict[str, dict[int, Orientation | None]] = {}
        boxes: dict[tuple[int, str], Box] = {}
        for idx, frame in enumerate(frames):
            width = frame.shape[1]
            for label in watched:
                detected = self._detector.detect(frame, (label,))
                if not detected:
                    continue
                box = max(detected, key=lambda b: b.area)
                boxes[(idx, label)] = box
                side = "left" if (box.x0 + box.x1) < width else "right"
                facing_x = self._pose.pose(frame, box).facing[0]
                if facing_x == 0.0:
                    continue  # ambiguous facing: no signal
                facing = "left" if facing_x < 0.0 else "right"
                observed.setdefault(label, {})[idx] = (side, facing)
        return observed, boxes

    def _eyeline_note(
        self,
        obligation: ObligationView,
        dominant: Mapping[str, Orientation],
        expected: Mapping[str, Orientation] | None,
        scene: int,
        contract: ContractView,
        world: WorldIndex,
    ) -> str:
        """Name the sibling single whose eyeline this take breaks, if any."""
        if expected is None or len(dominant) != 1:
            return ""
        (label, (_side, facing)) = next(iter(dominant.items()))
        counterparts = [other for other in expected if other != label]
        for sibling in world.sibling_geometry(scene, contract.shot_id):
            if sibling.check_id != AXIS_CHECK_ID or sibling.subject_id != obligation.subject_id:
                continue
            subjects = sibling.payload.get("subjects")
            if not isinstance(subjects, dict):
                continue
            for other in counterparts:
                entry = subjects.get(other)
                if isinstance(entry, dict) and entry.get("facing") == facing:
                    return (
                        f"eyeline breaks vs take {sibling.take_id} in {sibling.story_pos} "
                        f"({other} also faces {facing})"
                    )
        return ""

    def _axis_evidence(
        self,
        spans: Sequence[tuple[int, int]],
        frames: Sequence[NDArray[np.uint8]],
        boxes: Mapping[tuple[int, str], Box],
    ) -> dict[int, BlobRef]:
        if self._evidence_store is None or not spans:
            return {}
        evidence = {}
        for start, _end in spans:
            outline = [box for (idx, _label), box in sorted(boxes.items()) if idx == start]
            evidence[start] = self._evidence_store.put(annotate_frame(frames[start], outline))
        return evidence

    # -- gross layout ----------------------------------------------------------

    def _judge_layout(
        self,
        obligation: ObligationView,
        frames: Sequence[NDArray[np.uint8]],
        contract: ContractView,
        world: WorldIndex,
    ) -> CheckResult | None:
        label = subject_label(obligation)
        signatures: list[NDArray[np.float32] | None] = [
            _layout_signature(self._depth.depth_map(frame)) for frame in frames
        ]
        valid = [sig for sig in signatures if sig is not None]
        if not valid:
            return None  # no depth signal at all: unchecked, never a fail

        take_signature = np.stack(valid).mean(axis=0).astype(np.float32)
        observations: dict[str, JsonValue] = {"layout": [float(value) for value in take_signature]}
        siblings = [
            sibling
            for sibling in world.sibling_geometry(contract.story_pos.scene, contract.shot_id)
            if sibling.check_id == GEOMETRY_CHECK_ID
            and sibling.subject_id == obligation.subject_id
            and isinstance(sibling.payload.get("layout"), list)
        ]

        curve = np.full(len(frames), np.nan, dtype=np.float32)
        if not siblings:
            for idx, sig in enumerate(signatures):
                if sig is not None:
                    curve[idx] = 1.0  # first take: nothing to compare against
            spans: tuple[tuple[int, int], ...] = ()
            diagnosis = f"no sibling passing takes for {label} yet; layout recorded"
        else:
            stacked = np.stack(
                [np.asarray(sibling.payload["layout"], dtype=np.float32) for sibling in siblings]
            )
            reference = stacked.mean(axis=0)
            for idx, sig in enumerate(signatures):
                if sig is not None:
                    curve[idx] = _clamped_cosine(sig, reference)
            spans = failing_spans(curve, obligation.threshold, self._min_consecutive)
            first = siblings[0]
            if spans:
                diagnosis = (
                    f"layout differs from {len(siblings)} sibling passing take(s) of {label} "
                    f"(vs take {first.take_id} in {first.story_pos}) from frame {spans[0][0]}"
                )
            else:
                diagnosis = (
                    f"layout consistent with {len(siblings)} sibling passing take(s) of {label}"
                )
        return CheckResult(
            check_id=GEOMETRY_CHECK_ID,
            subject_id=obligation.subject_id,
            per_frame=curve,
            score=curve_score(curve),
            failing_spans=spans,
            diagnosis=diagnosis,
            evidence=self._layout_evidence(spans, frames),
            observations=observations,
        )

    def _layout_evidence(
        self,
        spans: Sequence[tuple[int, int]],
        frames: Sequence[NDArray[np.uint8]],
    ) -> dict[int, BlobRef]:
        if self._evidence_store is None or not spans:
            return {}
        return {
            start: self._evidence_store.put(annotate_frame(frames[start], [])) for start, _ in spans
        }


def _character_labels(contract: ContractView, world: WorldIndex) -> list[str]:
    """Detection labels of contracted characters (the establishing candidates)."""
    labels: list[str] = []
    for obligation in contract.obligations:
        if obligation.check_id != "appearance" or obligation.subject_kind != "entity_state":
            continue
        if world.entity_kind(split_subject(obligation.subject_id)[0]) != "character":
            continue
        label = obligation.params.get("label")
        if isinstance(label, str) and label not in labels:
            labels.append(label)
    return labels


def _frozen_orientations(frozen: Mapping[str, JsonValue]) -> dict[str, Orientation] | None:
    subjects = frozen.get("subjects")
    if not isinstance(subjects, dict) or not subjects:
        return None
    orientations: dict[str, Orientation] = {}
    for label, entry in subjects.items():
        if not isinstance(entry, dict):
            return None
        side, facing = entry.get("side"), entry.get("facing")
        if not isinstance(side, str) or not isinstance(facing, str):
            return None
        orientations[label] = (side, facing)
    return orientations


def _dominant(series: Mapping[int, Orientation | None]) -> Orientation | None:
    """The majority orientation of one subject; deterministic tie-break."""
    counts = Counter(value for value in series.values() if value is not None)
    if not counts:
        return None
    return min(counts.items(), key=lambda item: (-item[1], item[0]))[0]


def _layout_signature(depth_map: NDArray[np.float32]) -> NDArray[np.float32] | None:
    """Centered, normalized flattening of a depth map; None without signal."""
    flat = np.asarray(depth_map, dtype=np.float32).ravel()
    if flat.size == 0:
        return None
    centered = flat - flat.mean()
    norm = float(np.linalg.norm(centered))
    if norm < _SIGNATURE_EPS:
        return None
    return (centered / norm).astype(np.float32)


def _clamped_cosine(a: NDArray[np.float32], b: NDArray[np.float32]) -> float:
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denominator == 0.0:
        return 0.0
    return max(0.0, float(a @ b) / denominator)
