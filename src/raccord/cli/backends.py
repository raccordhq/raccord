"""Backend wiring: adapters → orchestrator ports.

Only the CLI layer may import both adapters and orchestrate (I1), so this is
where a concrete :class:`~raccord.adapters.ports.BackendAdapter` becomes the
orchestrator's :class:`~raccord.orchestrate.ports.RenderBackend`, paired
with the matching verifier stack and chain-frame machinery.
"""

from collections.abc import Callable
from dataclasses import dataclass

from raccord.adapters.fake_backend import (
    FAKE_CHECKPOINT_HASH,
    FAKE_CHECKPOINT_NAME,
    FAKE_FAMILY,
    FakeBackend,
    SyntheticFrameExtractor,
)
from raccord.adapters.ports import BackendAdapter
from raccord.compile.models import CapabilityProfile, ConditioningBundle
from raccord.compile.ports import FrameExtractor, FrameScorer
from raccord.core.errors import RaccordError
from raccord.lint.synthetic import SyntheticVerifier, tail_scorer_for
from raccord.orchestrate.ports import RenderBackend, RenderResult, Repairer, Verifier
from raccord.repair.synthetic import SyntheticColorRepairer, SyntheticIdentityRepairer
from raccord.world.store import WorldStore

BACKENDS = ("fake", "comfyui")


class AdapterBackend:
    """RenderBackend over any BackendAdapter (lower → submit → collect)."""

    def __init__(self, adapter: BackendAdapter) -> None:
        """Wrap a concrete adapter."""
        self._adapter = adapter

    def capabilities(self) -> CapabilityProfile:
        """The wrapped adapter's capability profile."""
        return self._adapter.capabilities()

    def render(self, bundle: ConditioningBundle) -> RenderResult:
        """Run one bundle through the adapter to completion."""
        job = self._adapter.lower(bundle)
        draft = self._adapter.collect(self._adapter.submit(job))
        gpu = draft.runtime_stats.get("gpu_seconds", 0.0)
        return RenderResult(
            video_bytes=draft.video_bytes,
            gpu_seconds=float(gpu) if isinstance(gpu, int | float) else 0.0,
            backend_graph_hash=draft.backend_graph_hash,
            template_id=job.template_id,
            template_version=job.template_version,
        )


@dataclass(frozen=True, slots=True)
class BackendWiring:
    """Everything the orchestrator needs for one backend choice."""

    backend: RenderBackend
    verifier: Verifier
    family: str
    frame_extractor: FrameExtractor
    frame_scorer_factory: Callable[[bytes], FrameScorer]
    repairers: tuple[Repairer, ...] = ()


def wire_backend(name: str, store: WorldStore) -> BackendWiring:
    """Resolve a backend by name, registering its pinned models if needed.

    Raises:
        RaccordError: For unknown backends, or for ``comfyui`` while the
            real HTTP client remains unwired (known M2 gap).
    """
    if name == "fake":
        _ensure_fake_checkpoint(store)
        return BackendWiring(
            backend=AdapterBackend(
                FakeBackend(store.blobs, pinned=store.registry_rows(FAKE_FAMILY))
            ),
            verifier=SyntheticVerifier(store),
            family=FAKE_FAMILY,
            frame_extractor=SyntheticFrameExtractor(),
            frame_scorer_factory=tail_scorer_for,
            # ladder step 4 (M7): the fake pipeline repairs identity and
            # tonal faults; prop inpainting stays a real-ML concern
            repairers=(SyntheticIdentityRepairer(), SyntheticColorRepairer()),
        )
    if name == "comfyui":
        raise RaccordError(
            "the comfyui backend needs the real HTTP ComfyClient, which is not "
            "wired yet (tracked M2 gap); use --backend fake"
        )
    raise RaccordError(f"unknown backend {name!r}; expected one of {list(BACKENDS)}")


def _ensure_fake_checkpoint(store: WorldStore) -> None:
    rows = store.registry_rows(FAKE_FAMILY)
    if not any(row.role == "checkpoint" for row in rows):
        store.register_model(FAKE_FAMILY, "checkpoint", FAKE_CHECKPOINT_NAME, FAKE_CHECKPOINT_HASH)
