"""Deterministic repairers over synthetic clips (the fake pipeline's step 4).

CPU-only production code (I5-clean), the repair-side counterpart of
:mod:`raccord.adapters.fake_backend` and :mod:`raccord.lint.synthetic`: the
repairers operate on synthetic clip descriptors exactly where real
implementations would operate on pixels. Both are pure functions of their
inputs — identical (clip, spans, canon) always produce byte-identical
repaired clips (I2).
"""

from collections import Counter
from collections.abc import Mapping, Sequence

from pydantic import JsonValue

from raccord.core.clips import (
    SyntheticClip,
    SyntheticFrame,
    decode_clip,
    encode_clip,
    unit_hash_vector,
)
from raccord.core.errors import RaccordError
from raccord.lint.models import ContractView, FrameSpan, Verdict
from raccord.repair.ports import RepairedDraft, RepairKind


def _covered_frames(spans: Sequence[FrameSpan], total: int) -> frozenset[int]:
    return frozenset(idx for start, end in spans for idx in range(start, min(end, total)))


def _localized(verdict: Verdict, check_id: str) -> bool:
    """Whether the verdict carries failing ``check_id`` spans with donors left."""
    failing = [r for r in verdict.per_check if r.check_id == check_id and r.failing_spans]
    if not failing:
        return False
    return all(
        len(_covered_frames(result.failing_spans, int(result.per_frame.shape[0])))
        < int(result.per_frame.shape[0])
        for result in failing
    )


def _nearest_donor(idx: int, covered: frozenset[int], total: int) -> int:
    """The intact frame nearest to ``idx``, earlier preferred (deterministic).

    Raises:
        RaccordError: If the failing spans cover every frame.
    """
    for distance in range(1, total):
        for candidate in (idx - distance, idx + distance):
            if 0 <= candidate < total and candidate not in covered:
                return candidate
    raise RaccordError("failing spans cover every frame; no intact frame to restore from")


def _span_params(strategy: str, spans: Sequence[FrameSpan]) -> dict[str, JsonValue]:
    return {"strategy": strategy, "spans": [[start, end] for start, end in spans]}


class SyntheticIdentityRepairer:
    """Face restore against the canonical pack, on clip descriptors.

    Inside each failing span, every face whose identity vector is not one
    the canonical pack paints is restored from the same face slot of the
    nearest intact frame — the descriptor analogue of a face-restore/swap
    pass. Faces already canonical (a legitimate state variant) are kept.
    """

    repairer_id = "synthetic-face-restore-v1"
    kind: RepairKind = "identity"

    def __init__(self, gpu_seconds: float = 6.0) -> None:
        """Configure the simulated GPU cost reported per repair."""
        self._gpu_seconds = gpu_seconds

    def can_repair(self, verdict: Verdict, contract: ContractView) -> bool:
        """Localized identity spans with at least one intact donor frame."""
        del contract  # the verdict's spans carry everything this fake needs
        return _localized(verdict, "identity")

    def repair(
        self,
        video_bytes: bytes,
        failing_spans: Sequence[FrameSpan],
        canon_refs: Mapping[str, tuple[bytes, ...]],
    ) -> RepairedDraft:
        """Restore non-canonical span faces from the nearest intact frame.

        Raises:
            RaccordError: If the spans cover every frame (no donor), or the
                bytes are not a synthetic clip.
        """
        clip = decode_clip(video_bytes)
        total = len(clip.frames)
        covered = _covered_frames(failing_spans, total)
        canonical = {unit_hash_vector(image) for pack in canon_refs.values() for image in pack}
        frames = list(clip.frames)
        for idx in sorted(covered):
            donor = clip.frames[_nearest_donor(idx, covered, total)]
            restored = tuple(
                face
                if face.vector in canonical
                else (donor.faces[slot] if slot < len(donor.faces) else face)
                for slot, face in enumerate(frames[idx].faces)
            )
            frames[idx] = SyntheticFrame(base_color=frames[idx].base_color, faces=restored)
        canon_subjects: list[JsonValue] = list(sorted(canon_refs))
        params: dict[str, JsonValue] = {
            **_span_params("donor-face-restore", failing_spans),
            "canon_subjects": canon_subjects,
        }
        return RepairedDraft(
            video_bytes=encode_clip(SyntheticClip(fps=clip.fps, frames=tuple(frames))),
            params=params,
            gpu_seconds=self._gpu_seconds,
        )


class SyntheticColorRepairer:
    """Scene-referred color match: span frames re-toned to the passing look.

    The repair target is the majority base color of the frames OUTSIDE the
    failing spans — the descriptor analogue of matching a tonal excursion
    back to the scene's passing material. Faces are untouched.
    """

    repairer_id = "synthetic-color-match-v1"
    kind: RepairKind = "color"

    def __init__(self, gpu_seconds: float = 3.0) -> None:
        """Configure the simulated GPU cost reported per repair."""
        self._gpu_seconds = gpu_seconds

    def can_repair(self, verdict: Verdict, contract: ContractView) -> bool:
        """Localized color spans with at least one intact donor frame."""
        del contract
        return _localized(verdict, "color")

    def repair(
        self,
        video_bytes: bytes,
        failing_spans: Sequence[FrameSpan],
        canon_refs: Mapping[str, tuple[bytes, ...]],
    ) -> RepairedDraft:
        """Re-tone span frames to the majority passing base color.

        Raises:
            RaccordError: If the spans cover every frame (nothing to match
                against), or the bytes are not a synthetic clip.
        """
        del canon_refs  # scene-referred: the passing frames ARE the reference
        clip = decode_clip(video_bytes)
        total = len(clip.frames)
        covered = _covered_frames(failing_spans, total)
        donors = [clip.frames[idx].base_color for idx in range(total) if idx not in covered]
        if not donors:
            raise RaccordError("failing spans cover every frame; no passing look to match")
        counts = Counter(donors)
        target = sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0][0]
        frames = [
            SyntheticFrame(base_color=target, faces=frame.faces) if idx in covered else frame
            for idx, frame in enumerate(clip.frames)
        ]
        return RepairedDraft(
            video_bytes=encode_clip(SyntheticClip(fps=clip.fps, frames=tuple(frames))),
            params=_span_params("scene-referred-majority", failing_spans),
            gpu_seconds=self._gpu_seconds,
        )
