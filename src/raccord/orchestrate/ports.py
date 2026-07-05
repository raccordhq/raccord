"""Ports of the orchestrator: backends and verifiers are injected (I1, I5).

The orchestrator may not import adapters (I1: orchestrate→compile, lint,
world, core), so it defines its own structural seams; the CLI — which may
import everything — wraps a concrete ``BackendAdapter`` into a
:class:`RenderBackend` and hands it in. Tests use deterministic fakes.
"""

from dataclasses import dataclass
from typing import Protocol

from raccord.compile.models import CapabilityProfile, ConditioningBundle
from raccord.lint.models import ContractView, Verdict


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
