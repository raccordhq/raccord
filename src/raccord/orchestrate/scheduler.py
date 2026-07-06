"""Phase scheduler (L3): generate-phase → verify-phase, ladder, budgets.

``run_batch`` drains the persistent queue in alternating phases — all
runnable generates, then all runnable verifies — so generator and verifier
stacks are never conceptually co-resident on the single GPU (with the fake
backend this is bookkeeping over a :class:`DeviceProfile` stub). The
escalation ladder reacts to ``repairable`` verdicts by enqueueing bounded
retries; exhausting the budget records a visible ``needs_human`` failure,
never a silent retry.
"""

from collections.abc import Callable
from dataclasses import dataclass, field

from pydantic import JsonValue
from rich.console import Console

from raccord.compile.bundle import build_manifest, compile_bundle
from raccord.compile.calibration import project_thresholds
from raccord.compile.contract import build_contract
from raccord.compile.defaults import load_family_defaults
from raccord.compile.models import Hardening
from raccord.compile.passes import CHAIN_TAIL_CANDIDATES
from raccord.compile.ports import FrameExtractor, FrameScorer
from raccord.core.errors import RaccordError
from raccord.lint.models import Verdict
from raccord.lint.verdict import persist_verdict
from raccord.orchestrate.ladder import chain_substitution_rank, hardening_for
from raccord.orchestrate.ports import RenderBackend, Verifier
from raccord.orchestrate.queue import JobQueue, JobRecord
from raccord.world.store import TakeRecord, WorldStore
from raccord.world.view import WorldSnapshot, WorldVersion

_PASSING = frozenset({"pass", "pass_with_warnings"})


def _manifest_thresholds(take: TakeRecord) -> dict[str, float] | None:
    """The thresholds snapshot stamped at render time, if the take has one.

    Pre-M5 takes carry none; verify then falls back to family defaults.
    """
    raw = take.manifest.get("thresholds")
    if not isinstance(raw, dict):
        return None
    return {
        key: float(value)
        for key, value in raw.items()
        if isinstance(key, str) and isinstance(value, int | float)
    }


@dataclass(frozen=True, slots=True)
class DeviceProfile:
    """Single-GPU device stub consumed by the phase scheduler."""

    vram_gb: float = 24.0
    phase_batch_size: int = 4


@dataclass(frozen=True, slots=True)
class Budgets:
    """Hard ladder budgets; exhaustion is a normal, visible outcome."""

    max_attempts: int = 3
    max_gpu_minutes: float = 10.0


@dataclass(slots=True)
class BatchReport:
    """What one ``run_batch`` call did."""

    generated: int = 0
    verified: int = 0
    ladder_retries: int = 0
    needs_human: list[str] = field(default_factory=list)
    failed_jobs: list[str] = field(default_factory=list)


class Orchestrator:
    """Drives shots through generate → verify → ladder on one backend."""

    def __init__(
        self,
        store: WorldStore,
        queue: JobQueue,
        backend: RenderBackend,
        verifier: Verifier,
        *,
        project_id: str,
        family: str,
        device: DeviceProfile | None = None,
        budgets: Budgets | None = None,
        frame_extractor: FrameExtractor | None = None,
        frame_scorer_factory: Callable[[bytes], FrameScorer] | None = None,
        console: Console | None = None,
    ) -> None:
        """Wire the scheduler to its store, queue, backend and verifier.

        Args:
            store: The project's world store.
            queue: The persistent job queue (same database).
            backend: Injected render backend (I1: adapters wired by cli).
            verifier: Injected check-suite runner.
            project_id: Stable project identity (feeds the seed policy).
            family: Model family to compile for.
            device: Phase batching stub; defaults to a 24 GB profile.
            budgets: Ladder budgets; defaults to 3 attempts / 10 GPU-minutes.
            frame_extractor: Decodes parent-take tails; required to chain.
            frame_scorer_factory: Builds a chain-frame scorer from a parent
                take's bytes; ``None`` chains on the last frame, unscored.
            console: Progress sink (tests pass a recording console).
        """
        self._store = store
        self._queue = queue
        self._backend = backend
        self._verifier = verifier
        self._project_id = project_id
        self._family = family
        self._device = device if device is not None else DeviceProfile()
        self._budgets = budgets if budgets is not None else Budgets()
        self._frame_extractor = frame_extractor
        self._frame_scorer_factory = frame_scorer_factory
        self._console = console if console is not None else Console()

    # -- planning ---------------------------------------------------------------

    def plan_shots(self, shot_ids: list[str]) -> dict[str, str]:
        """Enqueue attempt-1 generate+verify jobs; returns shot → verify job.

        Chained shots gain a dependency edge on their parent's verify job —
        a child never renders before the parent's verdict lands. Parents
        must appear before children (``WorldStore.list_shots`` story order
        satisfies this for well-formed scripts).

        Raises:
            RaccordError: If a chained shot's parent is not planned first.
        """
        verify_jobs: dict[str, str] = {}
        for shot_id in shot_ids:
            shot = self._store.shot(shot_id)
            generate_deps: list[str] = []
            if shot.parent_shot is not None:
                parent_verify = verify_jobs.get(shot.parent_shot) or self._latest_verify_job(
                    shot.parent_shot
                )
                if parent_verify is None:
                    raise RaccordError(
                        f"shot {shot_id!r} chains from {shot.parent_shot!r}, "
                        "which has no planned verify job; plan parents first"
                    )
                generate_deps.append(parent_verify)
            generate = self._queue.enqueue(
                "generate",
                shot_id,
                attempt=1,
                depends_on=generate_deps,
                payload={"hardening": None},
            )
            verify_jobs[shot_id] = self._queue.enqueue(
                "verify", shot_id, attempt=1, depends_on=[generate]
            )
        return verify_jobs

    # -- execution ----------------------------------------------------------------

    def run_batch(self) -> BatchReport:
        """Drain the queue in generate/verify phases; returns what happened.

        Raises:
            RaccordError: If jobs remain but none can run (mis-planned deps).
        """
        report = BatchReport()
        for stale in self._queue.requeue_running():
            self._console.print(f"[resume]   requeued crash-stranded job {stale}", markup=False)
        while True:
            report.failed_jobs.extend(self._queue.cascade_failures())
            progressed = 0
            for job in self._queue.runnable("generate", limit=self._device.phase_batch_size):
                self._run_guarded(self._run_generate, job, report)
                progressed += 1
            for job in self._queue.runnable("verify", limit=self._device.phase_batch_size):
                self._run_guarded(self._run_verify, job, report)
                progressed += 1
            if self._queue.pending() == 0:
                return report
            if progressed == 0:
                raise RaccordError(
                    f"{self._queue.pending()} job(s) pending but none runnable; "
                    "dependency graph is mis-planned"
                )

    def _run_guarded(
        self,
        run: "Callable[[JobRecord, BatchReport], None]",
        job: JobRecord,
        report: BatchReport,
    ) -> None:
        """Run one job; a failure fails THIS job, never the whole batch.

        Domain errors (``RaccordError``: backend refusals, missing chain
        inputs, compile failures) fail the job and let the batch continue —
        overnight runs must survive one bad shot. Unexpected exceptions
        also fail the job first (so the durable queue never wedges on a
        phantom ``running`` row) but then propagate: they are bugs.
        """
        try:
            run(job, report)
        except RaccordError as exc:
            self._queue.mark_failed(job.job_id, str(exc))
            report.failed_jobs.append(job.job_id)
            self._console.print(f"[{job.kind}] job {job.job_id} failed: {exc}", markup=False)
        except Exception as exc:
            self._queue.mark_failed(job.job_id, f"crashed: {exc}")
            raise

    # -- generate phase ------------------------------------------------------------

    def _run_generate(self, job: JobRecord, report: BatchReport) -> None:
        self._queue.mark_running(job.job_id)
        shot = self._store.shot(job.shot_id)
        parent_take, parent_video = self._chain_inputs(shot.parent_shot)
        raw_hardening = job.payload.get("hardening")
        hardening = Hardening.model_validate(raw_hardening) if raw_hardening is not None else None
        raw_rank = job.payload.get("chain_rank", 0)
        chain_rank = raw_rank if isinstance(raw_rank, int) else 0
        world = self._store.world()
        snapshot = world.at(shot.story_pos)
        defaults = load_family_defaults(self._family)
        scorer: FrameScorer | None = None
        if parent_video is not None and self._frame_scorer_factory is not None:
            scorer = self._frame_scorer_factory(parent_video)
        bundle = compile_bundle(
            project_id=self._project_id,
            shot=shot,
            world=snapshot,
            profile=self._backend.capabilities(),
            defaults=defaults,
            registry=self._store.registry_rows(self._family),
            attempt=job.attempt,
            blobs=self._store.blobs,
            parent_take=parent_take,
            parent_video=parent_video,
            frame_extractor=self._frame_extractor,
            frame_scorer=scorer,
            hardening=hardening,
            chain_rank=chain_rank,
        )
        result = self._backend.render(bundle)
        manifest = build_manifest(
            shot,
            bundle,
            template_id=result.template_id,
            template_version=result.template_version,
            backend_graph_hash=result.backend_graph_hash,
        )
        manifest["attempt"] = job.attempt
        manifest["project_id"] = self._project_id
        manifest["family"] = self._family
        manifest["hardening"] = hardening.model_dump(mode="json") if hardening is not None else None
        manifest["chain_source_take"] = parent_take.take_id if parent_take is not None else None
        manifest["chain_rank"] = chain_rank
        manifest["gpu_seconds"] = result.gpu_seconds
        # snapshot the calibrated thresholds this take will be judged by (M5):
        # verify reads them back so later calibration never rewrites history
        thresholds: dict[str, JsonValue] = {
            check_id: value
            for check_id, value in project_thresholds(defaults.thresholds, self._store).items()
        }
        manifest["thresholds"] = thresholds
        take_id = self._store.record_take(job.shot_id, manifest, result.video_bytes)
        self._queue.mark_done(job.job_id, take_id=take_id, gpu_seconds=result.gpu_seconds)
        report.generated += 1
        self._console.print(
            f"[generate] {shot.story_pos} attempt {job.attempt} "
            f"→ take {take_id} ({result.gpu_seconds:.0f}s gpu)",
            markup=False,
        )

    def _chain_inputs(self, parent_shot: str | None) -> tuple[TakeRecord | None, bytes | None]:
        if parent_shot is None:
            return None, None
        take = self._usable_take(parent_shot)
        if take is None:
            raise RaccordError(f"parent shot {parent_shot!r} has no passing take to chain from")
        return take, self._store.blobs.get(take.output_blob)

    def _usable_take(self, shot_id: str) -> TakeRecord | None:
        usable = None
        for take in self._store.takes_for_shot(shot_id):
            verdicts = self._store.verdicts_for_take(take.take_id)
            if verdicts and verdicts[-1].classification in _PASSING:
                usable = take
        return usable

    # -- verify phase -----------------------------------------------------------------

    def _run_verify(self, job: JobRecord, report: BatchReport) -> None:
        self._queue.mark_running(job.job_id)
        generate = self._queue.job(job.depends_on[0])
        if generate.take_id is None:
            self._queue.mark_failed(job.job_id, "generate dependency recorded no take")
            report.failed_jobs.append(job.job_id)
            return
        take = self._store.take(generate.take_id)
        shot = self._store.shot(job.shot_id)
        snapshot = self._snapshot_for_take(take)
        contract = build_contract(
            shot,
            snapshot,
            load_family_defaults(self._family),
            thresholds=_manifest_thresholds(take),
        )
        verdict = self._verifier.verify(self._store.blobs.get(take.output_blob), contract)
        persist_verdict(self._store, take.take_id, verdict)
        report.verified += 1
        self._console.print(
            f"[verify]   {shot.story_pos} attempt {job.attempt} → {verdict.classification}",
            markup=False,
        )
        if verdict.classification == "repairable":
            self._escalate(job, take.take_id, verdict, snapshot, report)
        else:
            self._queue.mark_done(job.job_id)

    def _snapshot_for_take(self, take: TakeRecord) -> WorldSnapshot:
        """Resolve the world exactly as the take saw it (two clocks, I4)."""
        shot = self._store.shot(take.shot_id)
        stored = take.manifest["world_version"]
        assert isinstance(stored, dict)
        version = WorldVersion(
            event_count=int(stored["event_count"]),  # type: ignore[arg-type]
            log_hash=str(stored["log_hash"]),
        )
        return self._store.world().at(shot.story_pos, version)

    def _escalate(
        self,
        job: JobRecord,
        take_id: str,
        verdict: Verdict,
        snapshot: WorldSnapshot,
        report: BatchReport,
    ) -> None:
        shot = self._store.shot(job.shot_id)
        next_attempt = job.attempt + 1
        gpu_minutes = self._queue.shot_gpu_seconds(job.shot_id) / 60.0
        gpu_exhausted = gpu_minutes >= self._budgets.max_gpu_minutes
        if next_attempt > self._budgets.max_attempts or gpu_exhausted:
            if not gpu_exhausted and self._substitute_chain_frame(job, take_id, report):
                return
            diagnosis = (
                f"needs_human: escalation budget exhausted after {job.attempt} attempt(s) "
                f"({gpu_minutes:.1f} gpu-minutes); last fault: {verdict.diagnosis}"
            )
            budget_scores: dict[str, JsonValue] = {
                "budget": {
                    "attempts": job.attempt,
                    "gpu_minutes": gpu_minutes,
                    "max_attempts": self._budgets.max_attempts,
                    "max_gpu_minutes": self._budgets.max_gpu_minutes,
                }
            }
            self._store.record_verdict(take_id, "fail", budget_scores, diagnosis)
            self._queue.mark_done(job.job_id, outcome="needs_human")
            report.needs_human.append(job.shot_id)
            self._console.print(
                f"[budget]   {shot.story_pos} needs_human after {job.attempt} attempt(s)",
                markup=False,
            )
            return
        hardening = hardening_for(verdict, snapshot, next_attempt)
        payload: dict[str, JsonValue] = {
            "hardening": hardening.model_dump(mode="json") if hardening is not None else None
        }
        generate = self._queue.enqueue(
            "generate", job.shot_id, attempt=next_attempt, payload=payload
        )
        verify = self._queue.enqueue(
            "verify", job.shot_id, attempt=next_attempt, depends_on=[generate]
        )
        # downstream jobs gated on this verdict (chained children) must now
        # wait for the retry's verdict instead — releasing them here would
        # run them against a parent that has no passing take yet
        self._queue.repoint_dependencies(job.job_id, verify)
        self._queue.mark_done(job.job_id, outcome="repairable: escalated")
        report.ladder_retries += 1
        step = "hardened " + hardening.attribute if hardening is not None else "re-seed"
        self._console.print(
            f"[ladder]   {shot.story_pos} attempt {next_attempt} queued ({step})", markup=False
        )

    def _substitute_chain_frame(self, job: JobRecord, take_id: str, report: BatchReport) -> bool:
        """Ladder step 3 (M5): re-enqueue on the next-best chain frame.

        Fires only for chained shots whose used chain frame scored poorly
        and only while candidates remain. The retry keeps the SAME attempt —
        the seed must not move, so the recompiled bundle differs from the
        failing one only in ``chain_frame`` — and re-points chained
        children at the new verify job like any other ladder retry.
        """
        shot = self._store.shot(job.shot_id)
        if (
            shot.parent_shot is None
            or self._frame_extractor is None
            or self._frame_scorer_factory is None
        ):
            return False
        take = self._store.take(take_id)
        source = take.manifest.get("chain_source_take")
        if not isinstance(source, str):
            return False
        parent_video = self._store.blobs.get(self._store.take(source).output_blob)
        frames = self._frame_extractor.extract_last_frames(parent_video, CHAIN_TAIL_CANDIDATES)
        scorer = self._frame_scorer_factory(parent_video)
        scores = [scorer.score_frame(frame) for frame in frames]
        used = take.manifest.get("chain_rank", 0)
        next_rank = chain_substitution_rank(scores, used if isinstance(used, int) else 0)
        if next_rank is None:
            return False
        # keep the failing take's conditioning (attempt AND hardening): the
        # recompiled bundle must differ from the failing one only in chain_frame
        payload: dict[str, JsonValue] = {
            "hardening": take.manifest.get("hardening"),
            "chain_rank": next_rank,
        }
        generate = self._queue.enqueue(
            "generate", job.shot_id, attempt=job.attempt, payload=payload
        )
        verify = self._queue.enqueue(
            "verify", job.shot_id, attempt=job.attempt, depends_on=[generate]
        )
        self._queue.repoint_dependencies(job.job_id, verify)
        self._queue.mark_done(job.job_id, outcome="repairable: chain frame substituted")
        report.ladder_retries += 1
        self._console.print(
            f"[ladder]   {shot.story_pos} chain-frame substitution queued (rank {next_rank})",
            markup=False,
        )
        return True

    def _latest_verify_job(self, shot_id: str) -> str | None:
        verify_jobs = [j for j in self._queue.jobs_for_shot(shot_id) if j.kind == "verify"]
        return verify_jobs[-1].job_id if verify_jobs else None
