"""Ports and job DTOs for render backends (I5).

``BackendAdapter`` is the seam every backend implements; ``ComfyClient`` is
the seam to a running ComfyUI server. HTTP and any heavy machinery live in
impl modules behind these Protocols; tests use deterministic fakes.
"""

from collections.abc import Mapping
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, JsonValue

from raccord.compile.models import CapabilityProfile, ConditioningBundle

JobStatus = Literal["queued", "running", "done", "failed"]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Job(_Frozen):
    """A lowered, backend-ready job: graph plus provenance hashes."""

    graph: dict[str, JsonValue]
    graph_hash: str
    bundle_hash: str
    template_id: str
    template_version: int


class JobHandle(_Frozen):
    """A submitted job; carries provenance so ``collect`` stays stateless."""

    job_id: str
    graph_hash: str
    template_id: str
    template_version: int


class TakeDraft(_Frozen):
    """Backend output before persistence: raw bytes plus provenance."""

    video_bytes: bytes
    runtime_stats: dict[str, JsonValue]
    backend_graph_hash: str


class BackendAdapter(Protocol):
    """A render backend: lower a bundle, submit it, collect the output."""

    def capabilities(self) -> CapabilityProfile:
        """What this backend accepts (reference budget, I2V, frames, res)."""
        ...

    def lower(self, bundle: ConditioningBundle) -> Job:
        """Deterministically lower a conditioning bundle to a backend job."""
        ...

    def submit(self, job: Job) -> JobHandle:
        """Queue the job; returns a handle for collection."""
        ...

    def collect(self, handle: JobHandle) -> TakeDraft:
        """Wait for completion and fetch the rendered output."""
        ...


class ComfyClient(Protocol):
    """Minimal seam to a ComfyUI server (queue, status, fetch).

    ``status`` distinguishes failure from still-running so callers never
    spin on a dead job.
    """

    def queue_prompt(self, graph: Mapping[str, JsonValue]) -> str:
        """Queue a workflow graph; returns the backend job id."""
        ...

    def status(self, job_id: str) -> JobStatus:
        """Current job state: queued | running | done | failed."""
        ...

    def fetch_output(self, job_id: str) -> bytes:
        """The rendered output bytes of a finished job."""
        ...
