"""Synthetic repairers: deterministic, span-local fixes over clip descriptors."""

from dataclasses import dataclass

import numpy as np

from raccord.core.clips import (
    SyntheticClip,
    SyntheticFace,
    SyntheticFrame,
    decode_clip,
    unit_hash_vector,
)
from raccord.core.errors import RaccordError
from raccord.core.storypos import StoryPos
from raccord.lint.models import CheckResult, ObligationView, Verdict
from raccord.repair.ports import Repairer
from raccord.repair.synthetic import SyntheticColorRepairer, SyntheticIdentityRepairer

REF_FRONT = b"repair-elena-front"
REF_DETAIL = b"repair-elena-detail"
CANON_REFS = {"e-elena/s-default": (REF_FRONT, REF_DETAIL)}

BASE = (10, 20, 30)
SHIFTED = (200, 40, 40)


@dataclass(frozen=True)
class _Contract:
    """Minimal structural ContractView (repairers judge the verdict only)."""

    shot_id: str = "shot-1"
    story_pos: StoryPos = StoryPos.parse("1.1")
    obligations: tuple[ObligationView, ...] = ()


def _face(ref: bytes) -> SyntheticFace:
    return SyntheticFace(
        2,
        8,
        15,
        40,
        vector=unit_hash_vector(ref),
        appearance=unit_hash_vector(b"appearance:" + ref),
    )


DRIFTED_FACE = SyntheticFace(
    2, 8, 15, 40, vector=unit_hash_vector(b"drifted"), appearance=unit_hash_vector(b"drifted-app")
)


def _clip(faces_per_frame: list[SyntheticFace | None], colors: list[tuple[int, int, int]]) -> bytes:
    from raccord.core.clips import encode_clip

    frames = tuple(
        SyntheticFrame(base_color=color, faces=(face,) if face is not None else ())
        for face, color in zip(faces_per_frame, colors, strict=True)
    )
    return encode_clip(SyntheticClip(fps=16.0, frames=frames))


def _verdict(check_id: str, spans: tuple[tuple[int, int], ...], total: int) -> Verdict:
    curve = np.ones(total, dtype=np.float32)
    for start, end in spans:
        curve[start:end] = 0.1
    result = CheckResult(
        check_id=check_id,
        subject_id="e-elena/s-default",
        per_frame=curve,
        score=float(curve.min()),
        failing_spans=spans,
        diagnosis="synthetic fault",
    )
    return Verdict(
        classification="repairable", per_check=(result,), unchecked=(), diagnosis="synthetic fault"
    )


# -- identity ---------------------------------------------------------------


def test_identity_repair_restores_span_faces_from_donor() -> None:
    canon = _face(REF_FRONT)
    faces: list[SyntheticFace | None] = [canon] * 12
    faces[4:8] = [DRIFTED_FACE] * 4
    video = _clip(faces, [BASE] * 12)

    draft = SyntheticIdentityRepairer().repair(video, [(4, 8)], CANON_REFS)

    repaired = decode_clip(draft.video_bytes)
    for idx in range(12):
        assert repaired.frames[idx].faces == (canon,), f"frame {idx}"
    # base colors untouched
    assert all(frame.base_color == BASE for frame in repaired.frames)


def test_identity_repair_leaves_canonical_faces_in_span_alone() -> None:
    """A span face already in the canonical pack is not the fault; keep it."""
    front, detail = _face(REF_FRONT), _face(REF_DETAIL)
    faces: list[SyntheticFace | None] = [front] * 10
    faces[5] = DRIFTED_FACE
    faces[6] = detail  # canonical, inside the failing span
    video = _clip(faces, [BASE] * 10)

    draft = SyntheticIdentityRepairer().repair(video, [(5, 7)], CANON_REFS)

    repaired = decode_clip(draft.video_bytes)
    assert repaired.frames[5].faces == (front,)  # restored from the donor
    assert repaired.frames[6].faces == (detail,)  # canonical variant kept


def test_identity_repair_is_deterministic_and_carries_params() -> None:
    faces: list[SyntheticFace | None] = [_face(REF_FRONT)] * 8
    faces[2:4] = [DRIFTED_FACE] * 2
    video = _clip(faces, [BASE] * 8)

    repairer = SyntheticIdentityRepairer(gpu_seconds=6.0)
    first = repairer.repair(video, [(2, 4)], CANON_REFS)
    second = repairer.repair(video, [(2, 4)], CANON_REFS)

    assert first.video_bytes == second.video_bytes
    assert first.params == second.params
    assert first.params["spans"] == [[2, 4]]
    assert first.gpu_seconds == 6.0
    assert repairer.kind == "identity"
    assert repairer.repairer_id


def test_identity_repair_without_donor_frame_raises() -> None:
    faces: list[SyntheticFace | None] = [DRIFTED_FACE] * 6
    video = _clip(faces, [BASE] * 6)
    try:
        SyntheticIdentityRepairer().repair(video, [(0, 6)], CANON_REFS)
    except RaccordError:
        return
    raise AssertionError("whole-clip repair must refuse: no donor frame exists")


def test_identity_can_repair_wants_localized_identity_spans() -> None:
    repairer: Repairer = SyntheticIdentityRepairer()
    contract = _Contract()
    assert repairer.can_repair(_verdict("identity", ((4, 8),), 12), contract)
    # whole-clip span leaves no donor
    assert not repairer.can_repair(_verdict("identity", ((0, 12),), 12), contract)
    # a color fault is not this repairer's kind
    assert not repairer.can_repair(_verdict("color", ((4, 8),), 12), contract)


# -- color --------------------------------------------------------------------


def test_color_repair_matches_span_to_passing_majority() -> None:
    face = _face(REF_FRONT)
    colors = [BASE] * 12
    colors[6:9] = [SHIFTED] * 3
    video = _clip([face] * 12, colors)

    draft = SyntheticColorRepairer().repair(video, [(6, 9)], {})

    repaired = decode_clip(draft.video_bytes)
    assert all(frame.base_color == BASE for frame in repaired.frames)
    # faces untouched by a tonal repair
    assert all(frame.faces == (face,) for frame in repaired.frames)


def test_color_repair_is_deterministic() -> None:
    colors = [BASE] * 8
    colors[3:5] = [SHIFTED] * 2
    video = _clip([None] * 8, colors)

    repairer = SyntheticColorRepairer(gpu_seconds=3.0)
    first = repairer.repair(video, [(3, 5)], {})
    second = repairer.repair(video, [(3, 5)], {})

    assert first.video_bytes == second.video_bytes
    assert first.gpu_seconds == 3.0
    assert repairer.kind == "color"


def test_color_can_repair_wants_localized_color_spans() -> None:
    repairer: Repairer = SyntheticColorRepairer()
    contract = _Contract()
    assert repairer.can_repair(_verdict("color", ((6, 9),), 12), contract)
    assert not repairer.can_repair(_verdict("color", ((0, 12),), 12), contract)
    assert not repairer.can_repair(_verdict("identity", ((6, 9),), 12), contract)
