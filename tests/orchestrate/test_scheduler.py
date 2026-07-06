"""Orchestrator: phases, chaining (acceptance 4), ladder + budgets (acceptance 2)."""

from io import StringIO
from pathlib import Path

import pytest
from rich.console import Console

from raccord.adapters.fake_backend import (
    FAKE_CHECKPOINT_HASH,
    FAKE_CHECKPOINT_NAME,
    FAKE_FAMILY,
    FakeBackend,
    SyntheticFrameExtractor,
)
from raccord.compile.bundle import bundle_hash, compile_bundle
from raccord.compile.defaults import load_family_defaults
from raccord.compile.models import Hardening
from raccord.core.clips import decode_clip
from raccord.core.errors import RaccordError
from raccord.lint.synthetic import SyntheticVerifier, synthetic_embedders, tail_scorer_for
from raccord.orchestrate.queue import JobQueue
from raccord.orchestrate.scheduler import Budgets, DeviceProfile, Orchestrator
from raccord.world.store import TakeRecord, WorldStore
from raccord.world.view import WorldVersion
from tests.orchestrate.fakes import (
    AdapterRenderBackend,
    ChainSeamBackend,
    DriftingBackend,
    ExplodingBackend,
    FlakyFirstRenderBackend,
)
from tests.world.fakes import character_descriptor

ELENA_FRONT = b"drift-elena-front"
ELENA_DETAIL = b"drift-elena-detail-43"  # positively correlated with the front ref


def _add_elena(store: WorldStore) -> str:
    entity = store.create_entity("Elena", character_descriptor())
    state = store.state_id(entity, "default")
    store.add_reference(entity, state, ELENA_FRONT, "front")
    store.add_reference(entity, state, ELENA_DETAIL, "detail")
    store.compute_embeddings(state, synthetic_embedders())
    store.register_model(FAKE_FAMILY, "checkpoint", FAKE_CHECKPOINT_NAME, FAKE_CHECKPOINT_HASH)
    return entity


def _orchestrator(
    store: WorldStore,
    queue: JobQueue,
    backend: AdapterRenderBackend | None = None,
    budgets: Budgets | None = None,
) -> Orchestrator:
    return Orchestrator(
        store,
        queue,
        backend if backend is not None else AdapterRenderBackend(FakeBackend(store.blobs)),
        SyntheticVerifier(store),
        project_id="proj",
        family=FAKE_FAMILY,
        device=DeviceProfile(vram_gb=24.0, phase_batch_size=4),
        budgets=budgets if budgets is not None else Budgets(),
        frame_extractor=SyntheticFrameExtractor(),
        frame_scorer_factory=tail_scorer_for,
        console=Console(file=StringIO(), width=120),
    )


def _latest_take(store: WorldStore, shot_id: str) -> TakeRecord:
    takes = store.takes_for_shot(shot_id)
    assert takes
    return takes[-1]


def test_run_batch_renders_and_verifies_every_shot(store: WorldStore, tmp_project: Path) -> None:
    entity = _add_elena(store)
    first = store.add_shot("1.1", [entity], "close")
    second = store.add_shot("1.2", [entity], "medium")
    with JobQueue(tmp_project) as queue:
        orchestrator = _orchestrator(store, queue)
        orchestrator.plan_shots([first, second])
        report = orchestrator.run_batch()

    assert (report.generated, report.verified) == (2, 2)
    assert report.needs_human == [] and report.failed_jobs == []
    for shot_id in (first, second):
        take = _latest_take(store, shot_id)
        (verdict,) = store.verdicts_for_take(take.take_id)
        assert verdict.classification == "pass"
        assert take.manifest["attempt"] == 1
        assert take.manifest["gpu_seconds"] == 30.0


def test_chained_shot_blocks_until_parent_verdict_lands(
    store: WorldStore, tmp_project: Path
) -> None:
    """Acceptance 4: the child's generate is dependency-gated on the parent verify."""
    entity = _add_elena(store)
    parent = store.add_shot("2.1", [entity], "wide")
    child = store.add_shot("2.2", [entity], "close", parent_shot=parent)
    with JobQueue(tmp_project) as queue:
        orchestrator = _orchestrator(store, queue)
        verify_jobs = orchestrator.plan_shots([parent, child])

        runnable = queue.runnable()
        assert [j.shot_id for j in runnable] == [parent]  # child gated
        child_generate = next(j for j in queue.jobs_for_shot(child) if j.kind == "generate")
        assert verify_jobs[parent] in child_generate.depends_on

        orchestrator.run_batch()

    parent_clip = decode_clip(store.blobs.get(_latest_take(store, parent).output_blob))
    child_clip = decode_clip(store.blobs.get(_latest_take(store, child).output_blob))
    # the child's first frame IS the parent's (scored) chain frame
    assert child_clip.frames[0] == parent_clip.frames[-1]
    assert child_clip.frames[1] != child_clip.frames[0]  # own seed elsewhere
    manifest = _latest_take(store, child).manifest
    assert manifest["attempt"] == 1


def test_chained_child_survives_parent_ladder_recovery(
    store: WorldStore, tmp_project: Path
) -> None:
    """The child stays gated through the parent's retry and chains from it."""
    entity = _add_elena(store)
    parent = store.add_shot("2.1", [entity], "wide")
    child = store.add_shot("2.2", [entity], "close", parent_shot=parent)
    with JobQueue(tmp_project) as queue:
        backend = FlakyFirstRenderBackend(FakeBackend(store.blobs))
        orchestrator = _orchestrator(store, queue, backend=backend)
        orchestrator.plan_shots([parent, child])
        report = orchestrator.run_batch()

    assert report.ladder_retries == 1
    assert report.failed_jobs == [] and report.needs_human == []
    parent_takes = store.takes_for_shot(parent)
    assert [t.manifest["attempt"] for t in parent_takes] == [1, 2]
    parent_verdicts = [store.verdicts_for_take(t.take_id)[-1].classification for t in parent_takes]
    assert parent_verdicts == ["repairable", "pass"]
    (child_take,) = store.takes_for_shot(child)
    assert store.verdicts_for_take(child_take.take_id)[-1].classification == "pass"
    # chained from the parent's PASSING attempt-2 take, not the drifted one
    assert child_take.manifest["chain_source_take"] == parent_takes[1].take_id


def test_crash_stranded_running_job_is_requeued(store: WorldStore, tmp_project: Path) -> None:
    """A job left 'running' by a crash must not wedge every future batch."""
    entity = _add_elena(store)
    shot_id = store.add_shot("1.1", [entity], "close")
    with JobQueue(tmp_project) as queue:
        _orchestrator(store, queue).plan_shots([shot_id])
        stranded = queue.runnable("generate")[0]
        queue.mark_running(stranded.job_id)  # simulated crash mid-flight
    with JobQueue(tmp_project) as queue:  # a fresh "process"
        report = _orchestrator(store, queue).run_batch()
        assert (report.generated, report.verified) == (1, 1)
        assert queue.job(stranded.job_id).state == "done"
    (take,) = store.takes_for_shot(shot_id)
    assert store.verdicts_for_take(take.take_id)[-1].classification == "pass"


def test_backend_failure_fails_one_shot_not_the_batch(store: WorldStore, tmp_project: Path) -> None:
    entity = _add_elena(store)
    doomed = store.add_shot("1.1", [entity], "close")
    healthy = store.add_shot("1.2", [entity], "medium")
    with JobQueue(tmp_project) as queue:
        backend = ExplodingBackend(FakeBackend(store.blobs), fail_pos="1.1")
        orchestrator = _orchestrator(store, queue, backend=backend)
        orchestrator.plan_shots([doomed, healthy])
        report = orchestrator.run_batch()

        assert report.generated == 1  # the healthy shot rendered
        assert len(report.failed_jobs) == 2  # doomed generate + cascaded verify
        doomed_generate = next(j for j in queue.jobs_for_shot(doomed) if j.kind == "generate")
        assert "backend exploded" in doomed_generate.outcome
    assert store.takes_for_shot(doomed) == ()
    (take,) = store.takes_for_shot(healthy)
    assert store.verdicts_for_take(take.take_id)[-1].classification == "pass"


def test_phase_batch_size_bounds_each_phase_pass(store: WorldStore, tmp_project: Path) -> None:
    """With batch size 1, generate and verify lines interleave per shot."""
    entity = _add_elena(store)
    shots = [store.add_shot(f"1.{n}", [entity], "close") for n in (1, 2)]
    sink = StringIO()
    with JobQueue(tmp_project) as queue:
        orchestrator = Orchestrator(
            store,
            queue,
            AdapterRenderBackend(FakeBackend(store.blobs)),
            SyntheticVerifier(store),
            project_id="proj",
            family=FAKE_FAMILY,
            device=DeviceProfile(vram_gb=24.0, phase_batch_size=1),
            console=Console(file=sink, width=120),
        )
        orchestrator.plan_shots(shots)
        orchestrator.run_batch()
    phases = [
        line.split("]")[0].strip("[").strip()
        for line in sink.getvalue().splitlines()
        if line.startswith("[")
    ]
    assert phases == ["generate", "verify", "generate", "verify"]


def test_unplanned_parent_is_rejected(store: WorldStore, tmp_project: Path) -> None:
    entity = _add_elena(store)
    parent = store.add_shot("2.1", [entity], "wide")
    child = store.add_shot("2.2", [entity], "close", parent_shot=parent)
    with JobQueue(tmp_project) as queue, pytest.raises(RaccordError, match="plan parents first"):
        _orchestrator(store, queue).plan_shots([child])


def test_ladder_reseeds_hardens_then_needs_human(store: WorldStore, tmp_project: Path) -> None:
    """Acceptance 2: attempt 2 re-seed, attempt 3 hardened, then exhaustion."""
    entity = _add_elena(store)
    shot_id = store.add_shot("3.1", [entity], "close")
    with JobQueue(tmp_project) as queue:
        backend = DriftingBackend(FakeBackend(store.blobs))
        orchestrator = _orchestrator(store, queue, backend=backend)
        orchestrator.plan_shots([shot_id])
        report = orchestrator.run_batch()

        assert report.ladder_retries == 2
        assert report.needs_human == [shot_id]

        takes = store.takes_for_shot(shot_id)
        assert [t.manifest["attempt"] for t in takes] == [1, 2, 3]

        # attempt seeds all differ and are reproducible from the manifests
        seeds = [t.manifest["seed"] for t in takes]
        assert len(set(seeds)) == 3
        shot = store.shot(shot_id)
        defaults = load_family_defaults(FAKE_FAMILY)
        for take in takes:
            stored = take.manifest["world_version"]
            assert isinstance(stored, dict)
            version = WorldVersion(
                event_count=int(stored["event_count"]),  # type: ignore[arg-type]
                log_hash=str(stored["log_hash"]),
            )
            raw_hardening = take.manifest["hardening"]
            attempt = take.manifest["attempt"]
            assert isinstance(attempt, int)
            recompiled = compile_bundle(
                project_id="proj",
                shot=shot,
                world=store.world().at(shot.story_pos, version),
                profile=defaults.capabilities,
                defaults=defaults,
                registry=store.registry_rows(FAKE_FAMILY),
                attempt=attempt,
                hardening=(
                    Hardening.model_validate(raw_hardening) if raw_hardening is not None else None
                ),
            )
            assert bundle_hash(recompiled) == take.manifest["bundle_hash"]

        # attempt 2 is a pure re-seed; attempt 3 carries the hardening hint
        assert takes[1].manifest["hardening"] is None
        hardening = takes[2].manifest["hardening"]
        assert isinstance(hardening, dict)
        assert hardening["attribute"] == "marks"

        # the hardened bundle differs exactly in block ordering/reference choice
        version_3 = takes[2].manifest["world_version"]
        assert isinstance(version_3, dict)
        world_3 = store.world().at(
            shot.story_pos,
            WorldVersion(
                event_count=int(version_3["event_count"]),  # type: ignore[arg-type]
                log_hash=str(version_3["log_hash"]),
            ),
        )

        def _attempt3(hard: Hardening | None):  # type: ignore[no-untyped-def]
            return compile_bundle(
                project_id="proj",
                shot=shot,
                world=world_3,
                profile=defaults.capabilities,
                defaults=defaults,
                registry=store.registry_rows(FAKE_FAMILY),
                attempt=3,
                hardening=hard,
            )

        hardened = _attempt3(Hardening.model_validate(hardening))
        plain = _attempt3(None)
        assert hardened.identity_blocks != plain.identity_blocks
        assert hardened.references != plain.references
        assert hardened.seed == plain.seed
        assert hardened.sampler_params == plain.sampler_params
        assert hardened.adapters == plain.adapters

        # exhaustion: final verdict row is fail(needs_human), job outcome visible
        last_verdicts = store.verdicts_for_take(takes[-1].take_id)
        assert last_verdicts[-1].classification == "fail"
        assert last_verdicts[-1].diagnosis.startswith("needs_human:")
        verify_jobs = [j for j in queue.jobs_for_shot(shot_id) if j.kind == "verify"]
        assert verify_jobs[-1].outcome == "needs_human"


def test_ladder_step3_substitutes_the_chain_frame(store: WorldStore, tmp_project: Path) -> None:
    """M5 acceptance: chained shot + poor parent tail → next-best chain frame.

    Attempts 1–3 chain on the rank-0 frame and keep failing; once attempts
    are exhausted, step 3 re-enqueues at the SAME attempt with rank 1 and
    the take passes. The substituted bundle keeps the failing take's seed
    and hardening — it differs only in the chain frame.
    """
    entity = _add_elena(store)
    parent = store.add_shot("4.1", [entity], "wide")
    child = store.add_shot("4.2", [entity], "close", parent_shot=parent)
    with JobQueue(tmp_project) as queue:
        backend = ChainSeamBackend(FakeBackend(store.blobs), parent_pos="4.1")
        orchestrator = _orchestrator(store, queue, backend=backend)
        orchestrator.plan_shots([parent, child])
        report = orchestrator.run_batch()

        assert report.needs_human == [] and report.failed_jobs == []
        assert report.ladder_retries == 3  # re-seed, harden, substitute

        takes = store.takes_for_shot(child)
        assert [t.manifest["attempt"] for t in takes] == [1, 2, 3, 3]
        assert [t.manifest["chain_rank"] for t in takes] == [0, 0, 0, 1]
        classifications = [store.verdicts_for_take(t.take_id)[-1].classification for t in takes]
        assert classifications == ["repairable", "repairable", "repairable", "pass"]

        # same attempt + same hardening: the retry differed only in chain_frame
        seam_take, substituted = takes[2], takes[3]
        assert substituted.manifest["seed"] == seam_take.manifest["seed"]
        assert substituted.manifest["hardening"] == seam_take.manifest["hardening"]
        assert substituted.manifest["bundle_hash"] != seam_take.manifest["bundle_hash"]

        # and it really chained on a different parent frame
        seam_frame = decode_clip(store.blobs.get(seam_take.output_blob)).frames[0]
        substituted_frame = decode_clip(store.blobs.get(substituted.output_blob)).frames[0]
        assert substituted_frame != seam_frame

        outcomes = [j.outcome for j in queue.jobs_for_shot(child) if j.kind == "verify"]
        assert "repairable: chain frame substituted" in outcomes


def test_calibrated_thresholds_snapshot_into_manifests(
    store: WorldStore, tmp_project: Path
) -> None:
    """M5: an override loosens FUTURE takes' thresholds; old snapshots stay put."""
    entity = _add_elena(store)
    first = store.add_shot("1.1", [entity], "close")
    second = store.add_shot("1.2", [entity], "close")
    defaults = load_family_defaults(FAKE_FAMILY)
    with JobQueue(tmp_project) as queue:
        orchestrator = _orchestrator(store, queue)
        orchestrator.plan_shots([first])
        orchestrator.run_batch()
        take_1 = _latest_take(store, first)
        assert take_1.manifest["thresholds"] == defaults.thresholds  # no feedback yet

        # a human overrides a failing identity verdict
        verdict_id = store.record_verdict(
            take_1.take_id,
            "repairable",
            {"checks": [{"check_id": "identity", "failing_spans": [[2, 8]]}]},
            "synthetic drift",
        )
        store.record_verdict_feedback(verdict_id, "accept", "override: looked fine")

        orchestrator.plan_shots([second])
        orchestrator.run_batch()

    thresholds = _latest_take(store, second).manifest["thresholds"]
    assert isinstance(thresholds, dict)
    assert thresholds["identity"] == pytest.approx(defaults.thresholds["identity"] - 0.02)
    assert thresholds["color"] == defaults.thresholds["color"]
    # the first take's snapshot is untouched: old verdicts stay interpretable
    stored = store.take(take_1.take_id).manifest["thresholds"]
    assert isinstance(stored, dict)
    assert stored["identity"] == defaults.thresholds["identity"]


def test_gpu_minute_budget_exhausts_before_max_attempts(
    store: WorldStore, tmp_project: Path
) -> None:
    entity = _add_elena(store)
    shot_id = store.add_shot("3.1", [entity], "close")
    with JobQueue(tmp_project) as queue:
        backend = DriftingBackend(FakeBackend(store.blobs))
        budgets = Budgets(max_attempts=5, max_gpu_minutes=0.4)  # 24s < one 30s take
        orchestrator = _orchestrator(store, queue, backend=backend, budgets=budgets)
        orchestrator.plan_shots([shot_id])
        report = orchestrator.run_batch()

    assert report.needs_human == [shot_id]
    takes = store.takes_for_shot(shot_id)
    assert len(takes) == 1  # no second attempt: gpu budget already gone
    verdicts = store.verdicts_for_take(takes[0].take_id)
    assert verdicts[-1].diagnosis.startswith("needs_human:")
