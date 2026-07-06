"""Ports of the repair layer: repairers and their model families (I5).

The :class:`Repairer` Protocol is what schedulers consume (the orchestrator
mirrors it structurally in its own ports, I1). The three port families
below are the seams real repair models sit behind — face restore/identity
swap for identity faults, video inpainting for prop faults, scene-referred
color matching for tonal faults. Tests and the fake pipeline use the
deterministic repairers in :mod:`raccord.repair.synthetic`; real
implementations belong in an impl module behind the ``[ml]`` extra and are
never imported by tests.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np
from numpy.typing import NDArray
from pydantic import JsonValue

from raccord.lint.models import Box, ContractView, FrameSpan, Verdict

RepairKind = Literal["identity", "prop", "color"]

REPAIR_KINDS: tuple[RepairKind, ...] = ("identity", "prop", "color")


@dataclass(frozen=True, slots=True)
class RepairedDraft:
    """What a repair pass produced, before it becomes an immutable take.

    ``params`` describes exactly what the repairer did (strategy, spans,
    knobs); its content hash lands in the repaired take's provenance so a
    repair is as reproducible as a render. ``gpu_seconds`` counts against
    the shot's escalation budget like any render attempt.
    """

    video_bytes: bytes
    params: dict[str, JsonValue]
    gpu_seconds: float


class Repairer(Protocol):
    """One targeted repair pass for one fault kind (ladder step 4)."""

    @property
    def repairer_id(self) -> str:
        """Stable identifier recorded in the repaired take's provenance."""
        ...

    @property
    def kind(self) -> RepairKind:
        """The fault kind this repairer addresses (identity/prop/color)."""
        ...

    def can_repair(self, verdict: Verdict, contract: ContractView) -> bool:
        """Whether this repairer can act on the verdict's failing spans."""
        ...

    def repair(
        self,
        video_bytes: bytes,
        failing_spans: Sequence[FrameSpan],
        canon_refs: Mapping[str, tuple[bytes, ...]],
    ) -> RepairedDraft:
        """Fix the failing spans; the original take's bytes are never touched.

        Args:
            video_bytes: The failing take's output blob.
            failing_spans: Half-open ``[start, end)`` frame ranges to repair.
            canon_refs: Reference-pack image bytes per failing obligation
                subject (``entity_id/state_id`` → pack), the canon the
                repair restores toward. May be empty for scene-referred
                repairs (color).

        Raises:
            RaccordError: If the clip cannot be repaired (e.g. the spans
                leave no intact material to restore from).
        """
        ...


# -- port families real repair models sit behind (I5) --------------------------


class FaceRestorer(Protocol):
    """Restores a degraded face in one frame (GFPGAN/CodeFormer-class)."""

    def restore(self, frame: NDArray[np.uint8], box: Box) -> NDArray[np.uint8]:
        """The frame with the face inside ``box`` restored."""
        ...


class IdentitySwapper(Protocol):
    """Swaps the face inside a box to a canonical identity (InSwapper-class)."""

    def swap(
        self, frame: NDArray[np.uint8], box: Box, canon_faces: Sequence[bytes]
    ) -> NDArray[np.uint8]:
        """The frame with the boxed face swapped toward the canonical pack."""
        ...


class VideoInpainter(Protocol):
    """Localized region inpainting across frames (ProPainter-class)."""

    def inpaint(
        self, frames: Sequence[NDArray[np.uint8]], masks: Sequence[NDArray[np.bool_]]
    ) -> list[NDArray[np.uint8]]:
        """Frames with each mask's region re-synthesized coherently."""
        ...


class ColorMatcher(Protocol):
    """Scene-referred color match against passing reference frames."""

    def match(
        self, frames: Sequence[NDArray[np.uint8]], reference: Sequence[NDArray[np.uint8]]
    ) -> list[NDArray[np.uint8]]:
        """Frames tonally matched to the reference frames' statistics."""
        ...
