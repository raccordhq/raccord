"""The supported public surface of raccord (M10): one narrow door.

Everything the CLI, the web UI, and the ComfyUI node pack need routes
through this module — open a project, compile a shot's conditioning,
inspect contracts, lint takes or external frames, drive the render queue,
record human feedback, reproduce takes, and round-trip external renders
back into the pipeline. From v0.2.0 on these functions are semver-committed
(documented in docs/api.md); everything outside :mod:`raccord.api` is
internal and may change without notice.

Layer position: ``api`` sits directly below ``cli`` and ``ui`` and above
every engine layer — the only module besides the CLI wiring allowed to
import adapters, orchestrate, repair, compile, lint, and report together
(I1; asserted in tests/test_architecture.py). Backend wiring lives here for
that reason: a concrete :class:`~raccord.adapters.ports.BackendAdapter`
becomes the orchestrator's ``RenderBackend``, paired with the matching
verifier stack, chain-frame machinery, and repairers.

Prompts remain compiler output (I6): the bundle's identity/motion/negative
blocks are returned for display and wiring into samplers, never for
editing.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fnmatch import fnmatch
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from pydantic import JsonValue

from raccord.adapters.fake_backend import (
    FAKE_CHECKPOINT_HASH,
    FAKE_CHECKPOINT_NAME,
    FAKE_FAMILY,
    FakeBackend,
    SyntheticFrameExtractor,
)
from raccord.adapters.ports import BackendAdapter
from raccord.compile.bundle import bundle_hash, compile_bundle
from raccord.compile.calibration import project_thresholds
from raccord.compile.contract import build_contract
from raccord.compile.defaults import load_family_defaults
from raccord.compile.models import (
    CapabilityProfile,
    ConditioningBundle,
    ContinuityContract,
    Hardening,
    Obligation,
    RuleProvenance,
)
from raccord.compile.ports import FrameExtractor, FrameScorer
from raccord.core.config import ProjectConfig, load_config
from raccord.core.errors import NotFoundError, RaccordError
from raccord.core.ids import BlobRef
from raccord.core.storypos import StoryPos
from raccord.lint.models import Verdict
from raccord.lint.ports import FrameVerifier
from raccord.lint.synthetic import SyntheticVerifier, synthetic_embedders, tail_scorer_for
from raccord.orchestrate.actions import (
    RepairRequest,
    enqueue_repair_for_take,
    manifest_thresholds,
    snapshot_for_take,
)
from raccord.orchestrate.ladder import RepairPolicy
from raccord.orchestrate.ports import RenderBackend, RenderResult, Repairer, Verifier
from raccord.orchestrate.queue import JobQueue
from raccord.orchestrate.scheduler import BatchReport, Budgets, DeviceProfile, Orchestrator
from raccord.repair.synthetic import SyntheticColorRepairer, SyntheticIdentityRepairer
from raccord.report.feedback import accept_take as _accept_take
from raccord.report.feedback import override_take as _override_take
from raccord.world.store import TakeRecord, VerdictRecord, WorldStore
from raccord.world.view import WorldSnapshot

__all__ = [
    "BACKENDS",
    "BatchReport",
    "ConditioningBundle",
    "ContinuityContract",
    "FrameVerifier",
    "NotFoundError",
    "Obligation",
    "OnProgress",
    "Project",
    "ProjectConfig",
    "RaccordError",
    "RepairRequest",
    "RerenderResult",
    "RuleProvenance",
    "StoryPos",
    "Verdict",
    "VerdictRecord",
    "WorldSnapshot",
    "accept_take",
    "blob_bytes",
    "calibrated_thresholds",
    "compile_shot",
    "enqueue_render",
    "enqueue_repair",
    "lint_take",
    "open_project",
    "override_take",
    "persist_take",
    "rerender_take",
    "run_pending",
    "shot_contract",
    "world_at",
]

BACKENDS = ("fake", "comfyui")

OnProgress = Callable[[str, dict[str, JsonValue]], None]
"""Structured progress hook: called with ``(event_kind, payload)`` per job."""

_PASSING = frozenset({"pass", "pass_with_warnings"})


# -- backend wiring (internal) --------------------------------------------------


class _AdapterBackend:
    """RenderBackend over any BackendAdapter (lower → submit → collect)."""

    def __init__(self, adapter: BackendAdapter) -> None:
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
class _BackendWiring:
    """Everything the orchestrator needs for one backend choice.

    ``frame_verifier`` (M10) serves the frames-first lint path (external
    frames, the ComfyUI node); ``None`` means the family has no frames-only
    verifier — the synthetic clip format is bytes-native by design, and
    real-ML stacks ship one behind the ``[ml]`` extra later.
    """

    backend: RenderBackend
    verifier: Verifier
    family: str
    frame_extractor: FrameExtractor
    frame_scorer_factory: Callable[[bytes], FrameScorer]
    repairers: tuple[Repairer, ...] = ()
    frame_verifier: FrameVerifier | None = None


def _wire_backend(name: str, store: WorldStore) -> _BackendWiring:
    """Resolve a backend by name, registering its pinned models if needed.

    Raises:
        RaccordError: For unknown backends, or for ``comfyui`` while the
            real HTTP client remains unwired (known M2 gap).
    """
    if name == "fake":
        _ensure_fake_checkpoint(store)
        return _BackendWiring(
            backend=_AdapterBackend(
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


# -- the project handle ----------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Project:
    """An opened raccord project: root directory, config, backend choice.

    Obtain one from :func:`open_project`; every facade function takes it
    first. The handle is immutable and connection-free — store and queue
    connections are opened per call (SQLite connections are per-thread), so
    a ``Project`` is safe to share across threads.
    """

    root: Path
    config: ProjectConfig
    backend: str
    family: str


def open_project(path: str | Path, *, backend: str | None = None) -> Project:
    """Open an initialized raccord project.

    Validates the backend choice eagerly (wiring it once), so a daemon or a
    node graph fails at open time, not mid-render.

    Args:
        path: The project directory (where ``.raccord`` lives).
        backend: Backend name (``fake`` | ``comfyui``); ``None`` uses the
            project config's ``default_backend``.

    Raises:
        RaccordError: If ``path`` is not an initialized project or the
            backend is unknown/unwired.
    """
    root = Path(path)
    config = load_config(root)
    name = backend if backend is not None else config.default_backend
    with WorldStore(root) as store:
        wiring = _wire_backend(name, store)
    return Project(root=root, config=config, backend=name, family=wiring.family)


# -- compile ----------------------------------------------------------------------


def compile_shot(
    project: Project,
    shot_id: str,
    backend: str | None = None,
    attempt: int = 0,
) -> tuple[ConditioningBundle, ContinuityContract]:
    """Compile one shot's conditioning bundle and continuity contract.

    The bundle is compiled exactly like the pipeline compiles it (same
    passes, same seed policy, same registry pins), at the current world
    version resolved AT the shot's story position (I4). Identical inputs
    return byte-identical bundles (I2). Chained shots resolve their chain
    frame from the parent's latest passing take.

    Note: the pipeline's first render is attempt 1; ``attempt`` selects the
    seed, so pass 1 to reproduce the queue's attempt-1 conditioning.

    Args:
        project: The opened project.
        shot_id: The shot to compile.
        backend: Backend override; ``None`` uses the project's.
        attempt: Attempt index for the seed policy (I7).

    Raises:
        NotFoundError: If the shot does not exist.
        RaccordError: If the shot chains from a parent with no passing take.
    """
    with WorldStore(project.root) as store:
        wiring = _wire_backend(backend if backend is not None else project.backend, store)
        shot = store.shot(shot_id)
        snapshot = store.world().at(shot.story_pos)
        defaults = load_family_defaults(wiring.family)
        parent_take, parent_video = _chain_inputs(store, shot.parent_shot)
        scorer: FrameScorer | None = None
        if parent_video is not None:
            scorer = wiring.frame_scorer_factory(parent_video)
        bundle = compile_bundle(
            project_id=project.config.project_id,
            shot=shot,
            world=snapshot,
            profile=wiring.backend.capabilities(),
            defaults=defaults,
            registry=store.registry_rows(wiring.family),
            attempt=attempt,
            blobs=store.blobs,
            parent_take=parent_take,
            parent_video=parent_video,
            frame_extractor=wiring.frame_extractor,
            frame_scorer=scorer,
        )
        contract = build_contract(
            shot, snapshot, defaults, thresholds=project_thresholds(defaults.thresholds, store)
        )
    return bundle, contract


def shot_contract(project: Project, shot_id: str) -> ContinuityContract:
    """A shot's continuity contract BEFORE rendering (contract preview).

    Compiled at the head world version with the project's calibrated
    thresholds — exactly what the next render would be judged against.
    Unlike :func:`compile_shot` this never needs a passing parent take, so
    it works on unrendered chained shots too.

    Raises:
        NotFoundError: If the shot does not exist.
    """
    with WorldStore(project.root) as store:
        shot = store.shot(shot_id)
        defaults = load_family_defaults(project.family)
        thresholds = project_thresholds(defaults.thresholds, store)
        snapshot = store.world().at(shot.story_pos)
        return build_contract(shot, snapshot, defaults, thresholds=thresholds)


def calibrated_thresholds(project: Project) -> dict[str, float]:
    """Per-check thresholds after project calibration (M5).

    Family defaults folded over the project's accept/override history —
    the base values `shot_contract` obligations are derived from.
    """
    with WorldStore(project.root) as store:
        defaults = load_family_defaults(project.family)
        return dict(project_thresholds(defaults.thresholds, store))


def world_at(project: Project, story_pos: str | StoryPos) -> WorldSnapshot:
    """The world bible resolved as of a story position (two clocks, I4).

    Entity states reflect every world event at or before ``story_pos``;
    rules are active-as-of the position. Wall-clock version is the head.
    """
    with WorldStore(project.root) as store:
        return store.world().at(story_pos)


# -- lint ----------------------------------------------------------------------------


def lint_take(
    project: Project,
    take_id: str | None = None,
    *,
    shot_id: str | None = None,
    frames: Sequence[NDArray[np.uint8]] | None = None,
    verifier: FrameVerifier | None = None,
) -> Verdict:
    """Judge a take — or external frames — against its continuity contract.

    Two modes, one code path (the same checks and verdict fusion the
    pipeline runs):

    - ``lint_take(project, take_id)``: re-verify a stored take's bytes with
      the project's verifier stack, against the contract rebuilt exactly as
      the pipeline built it (the take's own world version and threshold
      snapshot). Nothing is persisted — this is inspection, not a render.
    - ``lint_take(project, shot_id=..., frames=...)``: judge pre-decoded
      frames (the ComfyUI node path) against the shot's current contract
      (head world version, calibrated thresholds). Requires a
      :class:`~raccord.lint.ports.FrameVerifier` — ``verifier`` or the
      backend wiring's; the fake family is bytes-native and ships none.

    Raises:
        NotFoundError: If the take or shot does not exist.
        RaccordError: On mode misuse, or frames given with no frame
            verifier available.
    """
    if take_id is not None:
        if shot_id is not None or frames is not None or verifier is not None:
            raise RaccordError("lint_take takes EITHER take_id OR shot_id+frames, not both")
        with WorldStore(project.root) as store:
            wiring = _wire_backend(project.backend, store)
            take = store.take(take_id)
            shot = store.shot(take.shot_id)
            contract = build_contract(
                shot,
                snapshot_for_take(store, take),
                load_family_defaults(wiring.family),
                thresholds=manifest_thresholds(take),
            )
            return wiring.verifier.verify(store.blobs.get(take.output_blob), contract)
    if shot_id is None or frames is None:
        raise RaccordError("lint_take needs a take_id, or shot_id and frames together")
    with WorldStore(project.root) as store:
        wiring = _wire_backend(project.backend, store)
        chosen = verifier if verifier is not None else wiring.frame_verifier
        if chosen is None:
            raise RaccordError(
                f"family {wiring.family!r} has no frames-first verifier (its clip format "
                "is bytes-native); pass a FrameVerifier explicitly, or lint by take_id"
            )
        shot = store.shot(shot_id)
        defaults = load_family_defaults(wiring.family)
        contract = build_contract(
            shot,
            store.world().at(shot.story_pos),
            defaults,
            thresholds=project_thresholds(defaults.thresholds, store),
        )
        return chosen.verify_frames(list(frames), contract)


# -- render queue ---------------------------------------------------------------------


def enqueue_render(
    project: Project,
    pattern: str = "*",
    *,
    shot_ids: Sequence[str] | None = None,
) -> dict[str, str]:
    """Plan attempt-1 generate+verify jobs for matching shots.

    Selection is by story-position glob ``pattern`` (like ``raccord render``)
    or an explicit ``shot_ids`` list (the daemon's per-shot button). Returns
    ``{shot_id: verify_job_id}`` — empty when nothing matches. Jobs run when
    :func:`run_pending` drains the queue; the ladder and budgets apply there.

    Raises:
        NotFoundError: If an explicit shot id does not exist.
        RaccordError: If planning refuses (e.g. unplanned chain parent).
    """
    with WorldStore(project.root) as store, JobQueue(project.root) as queue:
        wiring = _wire_backend(project.backend, store)
        _refresh_embeddings(store)
        if shot_ids is None:
            selected = [
                shot.shot_id for shot in store.list_shots() if fnmatch(str(shot.story_pos), pattern)
            ]
        else:
            selected = [store.shot(shot_id).shot_id for shot_id in shot_ids]
        if not selected:
            return {}
        orchestrator = _orchestrator(store, queue, wiring, project.config)
        return orchestrator.plan_shots(selected)


def run_pending(project: Project, *, on_progress: OnProgress | None = None) -> BatchReport:
    """Drain the job queue once: generate/verify/repair phases, ladder, budgets.

    Exactly the batch the CLI's ``raccord render`` runs and the daemon's
    worker loops over. Returns what happened; an empty queue returns an
    all-zero report.

    Args:
        project: The opened project.
        on_progress: Structured progress hook (M9); the daemon's SSE stream
            taps in here. ``None`` disables emission.

    Raises:
        RaccordError: If jobs remain but none can run (mis-planned deps).
    """
    with WorldStore(project.root) as store, JobQueue(project.root) as queue:
        if queue.pending() == 0:
            return BatchReport()
        wiring = _wire_backend(project.backend, store)
        _refresh_embeddings(store)
        orchestrator = _orchestrator(store, queue, wiring, project.config, on_progress)
        return orchestrator.run_batch()


def enqueue_repair(project: Project, take_id: str) -> RepairRequest:
    """Enqueue a ladder-4 repair (+ re-verify) for a stored take, if eligible.

    Mirrors the scheduler's step-4 gates (localized spans, registered
    repairer, one repair per kind and attempt, repairer agreement). The jobs
    run on the next :func:`run_pending`.

    Raises:
        NotFoundError: If the take does not exist.
        RaccordError: If an eligibility gate refuses (message says which).
    """
    with WorldStore(project.root) as store, JobQueue(project.root) as queue:
        wiring = _wire_backend(project.backend, store)
        return enqueue_repair_for_take(
            store,
            queue,
            take_id,
            policy=_repair_policy(project.config),
            repairers=wiring.repairers,
            family=wiring.family,
        )


# -- human feedback ----------------------------------------------------------------


def accept_take(project: Project, take_id: str, note: str = "") -> VerdictRecord:
    """Record explicit human acceptance of a take (M5 calibration data).

    Returns the verdict the acceptance was recorded against.

    Raises:
        NotFoundError: If the take does not exist.
        RaccordError: If the take has no verdict yet.
    """
    with WorldStore(project.root) as store:
        return _accept_take(store, take_id, note)


def override_take(project: Project, take_id: str, reason: str) -> VerdictRecord:
    """Accept a take DESPITE its verdict (the L5 override-to-accept path).

    Returns the verdict that was overridden.

    Raises:
        NotFoundError: If the take does not exist.
        RaccordError: If the take has no verdict yet.
    """
    with WorldStore(project.root) as store:
        return _override_take(store, take_id, reason)


# -- reproduce & round-trip ----------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RerenderResult:
    """One reproduction: the new immutable take and the verified bundle hash."""

    take_id: str
    bundle_hash: str


def rerender_take(project: Project, take_id: str, backend: str | None = None) -> RerenderResult:
    """Reproduce a take from its manifest; asserts bundle-hash equality (I2).

    Recompiles the bundle at the take's pinned world version, refuses to
    submit if the hash moved, renders, and records a NEW take whose manifest
    carries ``rerender_of`` provenance (I3: nothing is overwritten).

    Raises:
        NotFoundError: If the take does not exist.
        RaccordError: If the recompiled bundle hash differs from the
            manifest's, or the manifest is malformed.
    """
    with WorldStore(project.root) as store:
        wiring = _wire_backend(backend if backend is not None else project.backend, store)
        take = store.take(take_id)
        shot = store.shot(take.shot_id)
        bundle = _recompile(store, take, wiring, project.config)
        recomputed = bundle_hash(bundle)
        if recomputed != take.manifest.get("bundle_hash"):
            raise RaccordError(
                f"recompiled bundle hash {recomputed} does not match the manifest's "
                f"{take.manifest.get('bundle_hash')}; refusing to submit (I2)"
            )
        result = wiring.backend.render(bundle)
        manifest = dict(take.manifest)
        manifest["rerender_of"] = take_id
        new_take = store.record_take(shot.shot_id, manifest, result.video_bytes)
    return RerenderResult(take_id=new_take, bundle_hash=recomputed)


def persist_take(
    project: Project, shot_id: str, video_bytes: bytes, *, source: str = "external"
) -> str:
    """Record an externally-rendered clip as a take (the node round-trip).

    The take is immutable and content-addressed like any other (I3). Its
    manifest declares external provenance instead of a conditioning bundle —
    such takes cannot be re-rendered, but they verify, accept, override, and
    export exactly like pipeline takes; the world version and threshold
    snapshot stamped here let :func:`lint_take` judge them faithfully later.

    Args:
        project: The opened project.
        shot_id: The shot the clip realizes.
        video_bytes: The rendered clip, in the family's clip format.
        source: Free-text provenance label (e.g. ``comfyui``).

    Returns:
        The new take's id.

    Raises:
        NotFoundError: If the shot does not exist.
    """
    with WorldStore(project.root) as store:
        shot = store.shot(shot_id)  # existence gate before any write
        defaults = load_family_defaults(project.family)
        head = store.head_version()
        thresholds: dict[str, JsonValue] = {
            check_id: value
            for check_id, value in project_thresholds(defaults.thresholds, store).items()
        }
        manifest: dict[str, JsonValue] = {
            "external": {"source": source},
            "attempt": 1,
            "project_id": project.config.project_id,
            "family": project.family,
            "world_version": {"event_count": head.event_count, "log_hash": head.log_hash},
            "thresholds": thresholds,
        }
        return store.record_take(shot.shot_id, manifest, video_bytes)


def blob_bytes(project: Project, sha256: str) -> bytes:
    """Bytes of one content-addressed blob (reference images, chain frames).

    Raises:
        RaccordError: If no blob with that hash exists.
    """
    with WorldStore(project.root) as store:
        return store.blobs.get(BlobRef(sha256))


# -- internals moved from the cli layer (M10) ----------------------------------------


def _chain_inputs(
    store: WorldStore, parent_shot: str | None
) -> tuple[TakeRecord | None, bytes | None]:
    """The parent's latest passing take and its bytes, exactly as the scheduler picks."""
    if parent_shot is None:
        return None, None
    usable = None
    for take in store.takes_for_shot(parent_shot):
        verdicts = store.verdicts_for_take(take.take_id)
        if verdicts and verdicts[-1].classification in _PASSING:
            usable = take
    if usable is None:
        raise RaccordError(f"parent shot {parent_shot!r} has no passing take to chain from")
    return usable, store.blobs.get(usable.output_blob)


def _orchestrator(
    store: WorldStore,
    queue: JobQueue,
    wiring: _BackendWiring,
    config: ProjectConfig,
    on_progress: OnProgress | None = None,
) -> Orchestrator:
    device = config.device_profile
    budgets = config.budgets
    return Orchestrator(
        store,
        queue,
        wiring.backend,
        wiring.verifier,
        project_id=config.project_id,
        family=wiring.family,
        device=DeviceProfile(vram_gb=device.vram_gb, phase_batch_size=device.phase_batch_size),
        budgets=Budgets(max_attempts=budgets.max_attempts, max_gpu_minutes=budgets.max_gpu_minutes),
        frame_extractor=wiring.frame_extractor,
        frame_scorer_factory=wiring.frame_scorer_factory,
        repairers=wiring.repairers,
        repair_policy=_repair_policy(config),
        on_progress=on_progress,
    )


def _repair_policy(config: ProjectConfig) -> RepairPolicy:
    return RepairPolicy(
        repair_first=config.repair.repair_first,
        max_repair_fraction=config.repair.max_repair_fraction,
    )


def _refresh_embeddings(store: WorldStore) -> int:
    """Compute missing/stale embeddings with the synthetic stack (fake path)."""
    snapshot = store.world().at("0.0")
    refreshed = 0
    for entity in snapshot.entities:
        for state in entity.states:
            if not state.references:
                continue
            rows = store.embeddings_for_state(state.state_id)
            if len(rows) < 3 or any(row.stale for row in rows.values()):
                store.compute_embeddings(state.state_id, synthetic_embedders())
                refreshed += 1
    return refreshed


def _recompile(
    store: WorldStore, take: TakeRecord, wiring: _BackendWiring, config: ProjectConfig
) -> ConditioningBundle:
    manifest = take.manifest
    if manifest.get("external") is not None:
        raise RaccordError(
            f"take {take.take_id!r} was persisted from an external render; "
            "it carries no conditioning bundle to recompile"
        )
    shot = store.shot(take.shot_id)
    snapshot = snapshot_for_take(store, take)
    family = manifest.get("family")
    if not isinstance(family, str):
        family = wiring.family
    attempt = manifest.get("attempt")
    if not isinstance(attempt, int):
        raise RaccordError(f"take {take.take_id!r} has no attempt in its manifest")
    raw_hardening = manifest.get("hardening")
    hardening = Hardening.model_validate(raw_hardening) if raw_hardening is not None else None
    raw_rank = manifest.get("chain_rank", 0)
    chain_rank = raw_rank if isinstance(raw_rank, int) else 0
    parent_take = None
    parent_video = None
    chain_source = manifest.get("chain_source_take")
    if isinstance(chain_source, str):
        parent_take = store.take(chain_source)
        parent_video = store.blobs.get(parent_take.output_blob)
    project_id = manifest.get("project_id")
    if not isinstance(project_id, str):
        project_id = config.project_id
    return compile_bundle(
        project_id=project_id,
        shot=shot,
        world=snapshot,
        profile=wiring.backend.capabilities(),
        defaults=load_family_defaults(family),
        registry=store.registry_rows(family),
        attempt=attempt,
        blobs=store.blobs,
        parent_take=parent_take,
        parent_video=parent_video,
        frame_extractor=wiring.frame_extractor,
        frame_scorer=(
            wiring.frame_scorer_factory(parent_video) if parent_video is not None else None
        ),
        hardening=hardening,
        chain_rank=chain_rank,
    )
