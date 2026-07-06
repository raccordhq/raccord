"""Value objects and protocols of the continuity linter (L4).

The linter judges takes against contracts compiled by L2 but may not import
it (I1: lint→world,core only). ``ObligationView``/``ContractView`` are
structural Protocols that ``raccord.compile.models`` types satisfy without
any import edge; the orchestrator (M4) and tests wire the layers together.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol

import numpy as np
from numpy.typing import NDArray
from pydantic import JsonValue

from raccord.core.errors import RaccordError
from raccord.core.ids import BlobRef
from raccord.core.storypos import StoryPos
from raccord.world.ports import EmbeddingKind
from raccord.world.store import VerdictClassification

FrameSpan = tuple[int, int]
"""A half-open frame range ``[start, end)`` in take frame indices."""


@dataclass(frozen=True, slots=True)
class Box:
    """Axis-aligned pixel box, half-open: ``[x0, x1) × [y0, y1)``."""

    x0: int
    y0: int
    x1: int
    y1: int

    def __post_init__(self) -> None:
        if self.x1 <= self.x0 or self.y1 <= self.y0:
            raise RaccordError(f"degenerate box: {self!r}")

    @property
    def area(self) -> int:
        """Pixel area of the box."""
        return (self.x1 - self.x0) * (self.y1 - self.y0)


@dataclass(frozen=True, slots=True)
class Pose:
    """A subject's pose in one frame (M6): keypoints plus facing direction.

    ``facing`` is a 2D screen-space vector; the sign of its x component is
    the screen direction (negative → screen-left, positive → screen-right).
    """

    keypoints: tuple[tuple[float, float], ...]
    facing: tuple[float, float]


def split_subject(subject_id: str) -> tuple[str, str]:
    """Split an ``entity_id/state_id`` obligation subject.

    Raises:
        RaccordError: If the subject is not of that form.
    """
    entity_id, sep, state_id = subject_id.partition("/")
    if not sep or not entity_id or not state_id:
        raise RaccordError(f"malformed entity_state subject: {subject_id!r}")
    return entity_id, state_id


class ObligationView(Protocol):
    """Structural view of one contract obligation (compiled in L2)."""

    @property
    def check_id(self) -> str: ...  # noqa: D102 - structural field
    @property
    def subject_kind(self) -> str: ...  # noqa: D102
    @property
    def subject_id(self) -> str: ...  # noqa: D102
    @property
    def params(self) -> Mapping[str, JsonValue]: ...  # noqa: D102
    @property
    def threshold(self) -> float: ...  # noqa: D102
    @property
    def semantic(self) -> bool: ...  # noqa: D102 - judge-only obligation (M7)


class ContractView(Protocol):
    """Structural view of a per-shot continuity contract (compiled in L2)."""

    @property
    def shot_id(self) -> str: ...  # noqa: D102
    @property
    def story_pos(self) -> StoryPos: ...  # noqa: D102
    @property
    def obligations(self) -> Sequence[ObligationView]: ...  # noqa: D102


def subject_label(obligation: ObligationView) -> str:
    """Human-readable ``Entity@state`` label for diagnoses."""
    entity = obligation.params.get("entity")
    state = obligation.params.get("state")
    if isinstance(entity, str) and isinstance(state, str):
        return f"{entity}@{state}"
    return obligation.subject_id


def detection_label(obligation: ObligationView) -> str:
    """The open-vocabulary detector query compiled into the obligation (M5).

    Raises:
        RaccordError: If the obligation carries no ``label`` param — the
            contract predates M5 and must be recompiled.
    """
    value = obligation.params.get("label")
    if not isinstance(value, str) or not value:
        raise RaccordError(
            f"{obligation.check_id} obligation for {obligation.subject_id} carries no "
            "detection label — recompile the contract (M5)"
        )
    return value


@dataclass(frozen=True, eq=False, slots=True)
class CheckResult:
    """One check's judgement of one obligation over a take's frames.

    ``per_frame`` is the score curve (``np.nan`` where the subject yields no
    signal in a frame, e.g. the face is not detected — absence is a presence
    concern, not drift). ``failing_spans`` are half-open ``[start, end)``
    frame ranges. ``summary`` is an optional per-take feature vector that the
    verdict engine persists so future sibling takes can compare against it.
    ``observations`` (M6) is a JSON payload persisted alongside — the
    geometry check records axis orientation and layout signatures there for
    sibling takes (and the scene-axis freeze) to read back.
    """

    check_id: str
    subject_id: str
    per_frame: NDArray[np.float32]
    score: float
    failing_spans: tuple[FrameSpan, ...]
    diagnosis: str
    evidence: dict[int, BlobRef] = field(default_factory=dict)
    summary: NDArray[np.float32] | None = None
    observations: dict[str, JsonValue] = field(default_factory=dict)


@dataclass(frozen=True, eq=False, slots=True)
class ColorStats:
    """Running color statistics aggregated over sibling passing takes."""

    mean: NDArray[np.float32]
    count: int


@dataclass(frozen=True, slots=True)
class GeometryObservation:
    """One persisted geometry observation of a sibling passing take (M6)."""

    take_id: str
    shot_id: str
    story_pos: StoryPos
    check_id: str
    subject_id: str
    payload: Mapping[str, JsonValue]


JudgeAnswer = Literal["pass", "fail", "undecidable"]


@dataclass(frozen=True, slots=True)
class JudgeDecision:
    """One semantic-judge consultation, recorded in verdict provenance (M7).

    ``obligation`` is the ``"check_id:subject_id"`` key the question served;
    a capped or format-breaking consultation is recorded too, with answer
    ``undecidable`` — judge involvement is never invisible.
    """

    obligation: str
    question: str
    answer: JudgeAnswer
    model_id: str


class Arbitrator(Protocol):
    """What verdict fusion may ask the semantic judge (M7).

    Consulted ONLY for semantic obligations and dead-band undecidables;
    rationing (the per-shot call cap) lives behind this seam.
    """

    def arbitrate(self, obligation: ObligationView, result: CheckResult | None) -> JudgeDecision:
        """Answer one obligation; ``result`` is the dead-band context, if any."""
        ...


@dataclass(frozen=True, eq=False, slots=True)
class Verdict:
    """Fused judgement of one take against its contract.

    Score curves ride inside ``per_check`` results. ``unchecked`` lists
    obligations (``"check_id:subject_id"``) that no supplied check served —
    surfaced, never silently passed. ``undecided`` (M7) lists obligations
    neither structure nor the judge could settle; ``judge`` records every
    judge consultation (the arbitration provenance).
    """

    classification: VerdictClassification
    per_check: tuple[CheckResult, ...]
    unchecked: tuple[str, ...]
    diagnosis: str
    undecided: tuple[str, ...] = ()
    judge: tuple[JudgeDecision, ...] = ()


class WorldIndex(Protocol):
    """What checks may ask the world (L1) while verifying one take."""

    def canonical_vector(self, state_id: str, kind: EmbeddingKind) -> NDArray[np.float32]:
        """The canonical embedding of an entity state.

        Raises:
            NotFoundError: If no embedding of that kind is stored.
            RaccordError: If the stored embedding is stale (the sync
                invariant forbids verifying against outdated canon).
        """
        ...

    def entity_kind(self, entity_id: str) -> str:
        """The entity's kind (``character``/``location``/...).

        Raises:
            EntityNotFoundError: If the entity does not exist.
        """
        ...

    def sibling_color_stats(self, scene: int, exclude_shot_id: str) -> ColorStats | None:
        """Running color stats of passing sibling takes; None if there are none."""
        ...

    def scene_axis(self, scene: int) -> Mapping[str, JsonValue] | None:
        """The scene's frozen axis of action, or ``None`` if unestablished (M6)."""
        ...

    def sibling_geometry(self, scene: int, exclude_shot_id: str) -> tuple[GeometryObservation, ...]:
        """Geometry observations persisted with passing sibling verdicts (M6)."""
        ...


class Check(Protocol):
    """One pluggable continuity check."""

    @property
    def check_id(self) -> str:
        """Stable check identifier, matched against obligation ``check_id``."""
        ...

    @property
    def needs(self) -> frozenset[str]:
        """Which contract obligation kinds (check ids) this check serves."""
        ...

    def run(
        self,
        frames: Sequence[NDArray[np.uint8]],
        contract: ContractView,
        world: WorldIndex,
    ) -> tuple[CheckResult, ...]:
        """Judge the obligations this check serves; one result per obligation."""
        ...
