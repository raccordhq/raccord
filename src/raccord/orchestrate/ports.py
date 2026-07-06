"""Ports of the orchestrator: backends, verifiers, repairers are injected (I1, I5).

The orchestrator may not import adapters or repair (I1: orchestrate→compile,
lint, world, core), so it defines its own structural seams; the CLI — which
may import everything — wraps a concrete ``BackendAdapter`` into a
:class:`RenderBackend` and hands concrete repairers (satisfying
:class:`Repairer` structurally, no import edge) in. Tests use deterministic
fakes.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from pydantic import JsonValue

from raccord.compile.models import CapabilityProfile, ConditioningBundle
from raccord.lint.models import ContractView, FrameSpan, Verdict


@dataclass(frozen=True, slots=True)
class RenderResult:
    """One completed render: output bytes plus provenance and cost."""

    video_bytes: bytes
    gpu_seconds: float
    backend_graph_hash: str
    template_id: str
    template_version: int


class RenderBackend(Protocol):
    """A render backend as the scheduler sees it: one bundle in, bytes out."""

    def capabilities(self) -> CapabilityProfile:
        """What the backend accepts (reference budget, I2V, frames, res)."""
        ...

    def render(self, bundle: ConditioningBundle) -> RenderResult:
        """Render one bundle to completion (lower → submit → collect)."""
        ...


class Verifier(Protocol):
    """A verifier as the scheduler sees it: judge one take against a contract."""

    def verify(self, video_bytes: bytes, contract: ContractView) -> Verdict:
        """Run the check suite over the take and fuse a verdict."""
        ...


class RepairDraftView(Protocol):
    """Structural view of a repaired-take draft (``repair.RepairedDraft``)."""

    @property
    def video_bytes(self) -> bytes: ...  # noqa: D102 - structural field
    @property
    def params(self) -> dict[str, JsonValue]: ...  # noqa: D102
    @property
    def gpu_seconds(self) -> float: ...  # noqa: D102


class Repairer(Protocol):
    """A targeted repair pass as the scheduler sees it (ladder step 4, M7).

    The canonical definition lives in :mod:`raccord.repair.ports`; this
    mirror keeps the layer map clean (orchestrate never imports repair) the
    same way :class:`RenderBackend` shields the adapters layer.
    """

    @property
    def repairer_id(self) -> str:
        """Stable identifier recorded in the repaired take's provenance."""
        ...

    @property
    def kind(self) -> str:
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
    ) -> RepairDraftView:
        """Fix the failing spans; never touches the original take's bytes."""
        ...
