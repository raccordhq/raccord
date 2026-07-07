"""UI-facing orchestrate actions (M9): repair-from-take, progress events."""

from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray
from pydantic import JsonValue

from raccord.adapters.fake_backend import (
    FAKE_CHECKPOINT_HASH,
    FAKE_CHECKPOINT_NAME,
    FAKE_FAMILY,
    FakeBackend,
    SyntheticFrameExtractor,
)
from raccord.core.clips import SyntheticClip, SyntheticFace, SyntheticFrame, decode_clip
from raccord.core.errors import RaccordError
from raccord.lint.features import color_features
from raccord.lint.synthetic import SyntheticVerifier, render_frames, synthetic_embedders
from raccord.orchestrate.actions import enqueue_repair_for_take
from raccord.orchestrate.ladder import RepairPolicy
from raccord.orchestrate.queue import JobQueue
from raccord.orchestrate.scheduler import Budgets, Orchestrator
from raccord.repair.synthetic import SyntheticColorRepairer, SyntheticIdentityRepairer
from raccord.world.ports import Embedder, EmbeddingKind
from raccord.world.store import WorldStore
from tests.orchestrate.fakes import ColorFaultBackend, DriftingBackend
from tests.world.fakes import character_descriptor, location_descriptor

CANON_COLOR = (40, 80, 120)
SHIFT_COLOR = (200, 40, 40)
COLOR_SPAN = (12, 17)


class _SceneCanonEmbedder:
    """color_signature canon over ``scene-color:R,G,B`` reference bytes."""

    @property
    def model_id(self) -> str:
        return "test-scene-canon-v1"

    def embed_image(self, png_bytes: bytes) -> NDArray[np.float32]:
        text = png_bytes.decode("utf-8").removeprefix("scene-color:")
        r, g, b = (int(part) for part in text.split(","))
        frame = SyntheticFrame(
            base_color=(r, g, b), faces=(SyntheticFace(2, 8, 15, 40, vector=(1.0,)),)
        )
        return color_features(render_frames(SyntheticClip(fps=16.0, frames=(frame,)))[0])


def _add_alley(store: WorldStore) -> str:
    entity = store.create_entity("Alley", location_descriptor())
    state = store.state_id(entity, "default")
    store.add_reference(entity, state, b"scene-color:40,80,120", "front")
    embedders: dict[EmbeddingKind, Embedder] = {
        **synthetic_embedders(),
        "color_signature": _SceneCanonEmbedder(),
    }
    store.compute_embeddings(state, embedders)
    store.register_model(FAKE_FAMILY, "checkpoint", FAKE_CHECKPOINT_NAME, FAKE_CHECKPOINT_HASH)
    return entity


def _add_elena(store: WorldStore) -> str:
    entity = store.create_entity("Elena", character_descriptor())
    state = store.state_id(entity, "default")
    store.add_reference(entity, state, b"drift-elena-front", "front")
    store.add_reference(entity, state, b"drift-elena-detail-43", "detail")
    store.compute_embeddings(state, synthetic_embedders())
    store.register_model(FAKE_FAMILY, "checkpoint", FAKE_CHECKPOINT_NAME, FAKE_CHECKPOINT_HASH)
    return entity


def _orchestrator(
    store: WorldStore,
    queue: JobQueue,
    backend: object,
    repairers: tuple[object, ...] = (),
    on_progress: object = None,
) -> Orchestrator:
    from io import StringIO

    from rich.console import Console

    return Orchestrator(
        store,
        queue,
        backend,  # type: ignore[arg-type]
        SyntheticVerifier(store),
        project_id="proj",
        family=FAKE_FAMILY,
        budgets=Budgets(),
        frame_extractor=SyntheticFrameExtractor(),
        repairers=repairers,  # type: ignore[arg-type]
        console=Console(file=StringIO(), width=120),
        on_progress=on_progress,  # type: ignore[arg-type]
    )


def _exhausted_color_take(store: WorldStore, queue: JobQueue) -> str:
    """Render a shot whose color fault exhausts the ladder (no repairers)."""
    entity = _add_alley(store)
    shot_id = store.add_shot("4.1", [entity], "wide")
    backend = ColorFaultBackend(FakeBackend(store.blobs), CANON_COLOR, SHIFT_COLOR, COLOR_SPAN)
    orchestrator = _orchestrator(store, queue, backend)
    orchestrator.plan_shots([shot_id])
    report = orchestrator.run_batch()
    assert report.needs_human == [shot_id]
    return store.takes_for_shot(shot_id)[-1].take_id


def test_enqueue_repair_for_take_runs_ladder_step_4(store: WorldStore, tmp_project: Path) -> None:
    """A human-triggered repair on an exhausted take repairs and re-verifies."""
    with JobQueue(tmp_project) as queue:
        take_id = _exhausted_color_take(store, queue)
        take = store.take(take_id)

        request = enqueue_repair_for_take(
            store,
            queue,
            take_id,
            policy=RepairPolicy(),
            repairers=(SyntheticColorRepairer(),),
            family=FAKE_FAMILY,
        )
        assert request.kind == "color"
        repair_job = queue.job(request.repair_job_id)
        assert repair_job.kind == "repair"
        assert repair_job.payload["take_id"] == take_id
        verify_job = queue.job(request.verify_job_id)
        assert verify_job.depends_on == (request.repair_job_id,)

        backend = ColorFaultBackend(FakeBackend(store.blobs), CANON_COLOR, SHIFT_COLOR, COLOR_SPAN)
        worker = _orchestrator(store, queue, backend, repairers=(SyntheticColorRepairer(),))
        report = worker.run_batch()
        assert report.repaired == 1

        repaired = store.takes_for_shot(take.shot_id)[-1]
        provenance = repaired.manifest["repair"]
        assert isinstance(provenance, dict)
        assert provenance["repaired_from"] == take_id
        assert store.verdicts_for_take(repaired.take_id)[-1].classification == "pass"
        clip = decode_clip(store.blobs.get(repaired.output_blob))
        assert all(frame.base_color == CANON_COLOR for frame in clip.frames)


def test_enqueue_repair_refuses_duplicates_and_ineligible_takes(
    store: WorldStore, tmp_project: Path
) -> None:
    with JobQueue(tmp_project) as queue:
        take_id = _exhausted_color_take(store, queue)
        policy = RepairPolicy()

        # unregistered fault kind: nothing can act on the plan
        with pytest.raises(RaccordError, match="not repair-eligible"):
            enqueue_repair_for_take(
                store,
                queue,
                take_id,
                policy=policy,
                repairers=(SyntheticIdentityRepairer(),),
                family=FAKE_FAMILY,
            )

        enqueue_repair_for_take(
            store,
            queue,
            take_id,
            policy=policy,
            repairers=(SyntheticColorRepairer(),),
            family=FAKE_FAMILY,
        )
        # one repair per (kind, attempt): a second identical request must refuse
        with pytest.raises(RaccordError, match="already"):
            enqueue_repair_for_take(
                store,
                queue,
                take_id,
                policy=policy,
                repairers=(SyntheticColorRepairer(),),
                family=FAKE_FAMILY,
            )


def test_enqueue_repair_refuses_widespread_and_passing_takes(
    store: WorldStore, tmp_project: Path
) -> None:
    with JobQueue(tmp_project) as queue:
        entity = _add_elena(store)
        # 7 of 32 drifted frames: repairable classification, NOT repair-localized
        shot_id = store.add_shot("3.1", [entity], "close")
        backend = DriftingBackend(FakeBackend(store.blobs), drift_frames=7)
        orchestrator = _orchestrator(store, queue, backend)
        orchestrator.plan_shots([shot_id])
        orchestrator.run_batch()
        widespread = store.takes_for_shot(shot_id)[-1].take_id
        with pytest.raises(RaccordError, match="not repair-eligible"):
            enqueue_repair_for_take(
                store,
                queue,
                widespread,
                policy=RepairPolicy(),
                repairers=(SyntheticIdentityRepairer(),),
                family=FAKE_FAMILY,
            )

        # a passing take offers nothing to repair
        clean_shot = store.add_shot("3.2", [entity], "close")
        clean = _orchestrator(store, queue, FakeBackendAdapter(store))
        clean.plan_shots([clean_shot])
        clean.run_batch()
        passing = store.takes_for_shot(clean_shot)[-1].take_id
        assert store.verdicts_for_take(passing)[-1].classification == "pass"
        with pytest.raises(RaccordError, match="repairable"):
            enqueue_repair_for_take(
                store,
                queue,
                passing,
                policy=RepairPolicy(),
                repairers=(SyntheticColorRepairer(),),
                family=FAKE_FAMILY,
            )

        # a take with no verdict at all
        bare = store.record_take(clean_shot, {"attempt": 1}, b"bare")
        with pytest.raises(RaccordError, match="verdict"):
            enqueue_repair_for_take(
                store,
                queue,
                bare,
                policy=RepairPolicy(),
                repairers=(SyntheticColorRepairer(),),
                family=FAKE_FAMILY,
            )


class FakeBackendAdapter:
    """Plain passing backend (mirrors tests.orchestrate.fakes wiring)."""

    def __init__(self, store: WorldStore) -> None:
        self._backend = FakeBackend(store.blobs)

    def capabilities(self) -> object:
        return self._backend.capabilities()

    def render(self, bundle: object) -> object:
        from raccord.orchestrate.ports import RenderResult

        job = self._backend.lower(bundle)  # type: ignore[arg-type]
        draft = self._backend.collect(self._backend.submit(job))
        gpu = draft.runtime_stats.get("gpu_seconds", 0.0)
        assert isinstance(gpu, int | float)
        return RenderResult(
            video_bytes=draft.video_bytes,
            gpu_seconds=float(gpu),
            backend_graph_hash=draft.backend_graph_hash,
            template_id=job.template_id,
            template_version=job.template_version,
        )


def test_on_progress_emits_pipeline_events(store: WorldStore, tmp_project: Path) -> None:
    """The scheduler narrates: generate → verify → ladder/repair → batch_done."""
    entity = _add_alley(store)
    shot_id = store.add_shot("4.2", [entity], "wide")
    events: list[tuple[str, dict[str, JsonValue]]] = []
    with JobQueue(tmp_project) as queue:
        backend = ColorFaultBackend(FakeBackend(store.blobs), CANON_COLOR, SHIFT_COLOR, COLOR_SPAN)
        orchestrator = _orchestrator(
            store,
            queue,
            backend,
            repairers=(SyntheticColorRepairer(),),
            on_progress=lambda kind, data: events.append((kind, dict(data))),
        )
        orchestrator.plan_shots([shot_id])
        orchestrator.run_batch()

    kinds = [kind for kind, _ in events]
    # color is repair_first: generate → verify(repairable) → ladder → repair → verify(pass)
    assert kinds == ["generate", "verify", "ladder", "repair", "verify", "batch_done"]
    generate = events[0][1]
    assert generate["shot_id"] == shot_id
    assert generate["attempt"] == 1
    assert isinstance(generate["take_id"], str)
    first_verify, last_verify = events[1][1], events[4][1]
    assert first_verify["classification"] == "repairable"
    assert last_verify["classification"] == "pass"
    batch = events[5][1]
    assert batch["generated"] == 1
    assert batch["repaired"] == 1
