"""Ladder step 4 (M7 acceptance 1–3): targeted repair passes in the pipeline."""

from collections.abc import Mapping, Sequence
from io import StringIO
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from rich.console import Console

from raccord.adapters.fake_backend import (
    FAKE_CHECKPOINT_HASH,
    FAKE_CHECKPOINT_NAME,
    FAKE_FAMILY,
    FakeBackend,
    SyntheticFrameExtractor,
)
from raccord.core.clips import SyntheticClip, SyntheticFace, SyntheticFrame, decode_clip
from raccord.lint.features import color_features
from raccord.lint.models import ContractView, FrameSpan, Verdict
from raccord.lint.synthetic import (
    SyntheticVerifier,
    render_frames,
    synthetic_embedders,
    tail_scorer_for,
)
from raccord.orchestrate.ladder import RepairPolicy
from raccord.orchestrate.ports import Repairer
from raccord.orchestrate.queue import JobQueue
from raccord.orchestrate.scheduler import Budgets, Orchestrator
from raccord.repair.ports import RepairedDraft
from raccord.repair.synthetic import SyntheticColorRepairer, SyntheticIdentityRepairer
from raccord.world.ports import Embedder, EmbeddingKind
from raccord.world.store import WorldStore
from tests.orchestrate.fakes import AdapterRenderBackend, ColorFaultBackend, DriftingBackend
from tests.world.fakes import character_descriptor, location_descriptor

LOCALIZED_FRAMES = 5
"""5 of 32 frames = 15.6% — a span (>= 5 consecutive) inside the 20% repair gate."""

WIDESPREAD_FRAMES = 7
"""7 of 32 frames = 21.9% — still repairable (< 25%) but not repair-localized."""

CANON_COLOR = (40, 80, 120)
SHIFT_COLOR = (200, 40, 40)
COLOR_SPAN = (12, 17)

# same pack bytes as test_scheduler: the detail ref's hash vector is
# positively correlated with the front ref, so the undrifted canon verifies
ELENA_FRONT = b"drift-elena-front"
ELENA_DETAIL = b"drift-elena-detail-43"


def _add_elena(store: WorldStore) -> str:
    entity = store.create_entity("Elena", character_descriptor())
    state = store.state_id(entity, "default")
    store.add_reference(entity, state, ELENA_FRONT, "front")
    store.add_reference(entity, state, ELENA_DETAIL, "detail")
    store.compute_embeddings(state, synthetic_embedders())
    store.register_model(FAKE_FAMILY, "checkpoint", FAKE_CHECKPOINT_NAME, FAKE_CHECKPOINT_HASH)
    return entity


class SceneCanonEmbedder:
    """color_signature canon: features of a rendered canon-tone frame.

    Reference bytes name the scene tone (``scene-color:R,G,B``); the canon
    is the color signature of a rendered frame with that base color and one
    painted face — exactly what a passing take's frames look like.
    """

    @property
    def model_id(self) -> str:
        return "test-scene-canon-v1"

    def embed_image(self, png_bytes: bytes) -> NDArray[np.float32]:
        text = png_bytes.decode("utf-8").removeprefix("scene-color:")
        r, g, b = (int(part) for part in text.split(","))
        frame = SyntheticFrame(
            base_color=(r, g, b), faces=(SyntheticFace(2, 8, 15, 40, vector=(1.0,)),)
        )
        clip = SyntheticClip(fps=16.0, frames=(frame,))
        return color_features(render_frames(clip)[0])


def _add_alley(store: WorldStore) -> str:
    entity = store.create_entity("Alley", location_descriptor())
    state = store.state_id(entity, "default")
    store.add_reference(entity, state, b"scene-color:40,80,120", "front")
    embedders: dict[EmbeddingKind, Embedder] = {
        **synthetic_embedders(),
        "color_signature": SceneCanonEmbedder(),
    }
    store.compute_embeddings(state, embedders)
    store.register_model(FAKE_FAMILY, "checkpoint", FAKE_CHECKPOINT_NAME, FAKE_CHECKPOINT_HASH)
    return entity


class _StuckColorRepairer:
    """A repairer that spends GPU minutes but never fixes anything."""

    repairer_id = "test-stuck-color-v1"
    kind = "color"

    def __init__(self, gpu_seconds: float = 30.0) -> None:
        self._gpu_seconds = gpu_seconds

    def can_repair(self, verdict: Verdict, contract: ContractView) -> bool:
        del verdict, contract
        return True

    def repair(
        self,
        video_bytes: bytes,
        failing_spans: Sequence[FrameSpan],
        canon_refs: Mapping[str, tuple[bytes, ...]],
    ) -> RepairedDraft:
        del failing_spans, canon_refs
        return RepairedDraft(
            video_bytes=video_bytes, params={"strategy": "noop"}, gpu_seconds=self._gpu_seconds
        )


def _orchestrator(
    store: WorldStore,
    queue: JobQueue,
    backend: AdapterRenderBackend,
    repairers: Sequence[Repairer],
    budgets: Budgets | None = None,
    policy: RepairPolicy | None = None,
) -> Orchestrator:
    return Orchestrator(
        store,
        queue,
        backend,
        SyntheticVerifier(store),
        project_id="proj",
        family=FAKE_FAMILY,
        budgets=budgets if budgets is not None else Budgets(),
        frame_extractor=SyntheticFrameExtractor(),
        frame_scorer_factory=tail_scorer_for,
        repairers=repairers,
        repair_policy=policy,
        console=Console(file=StringIO(), width=120),
    )


def test_localized_identity_fault_repairs_and_reverifies(
    store: WorldStore, tmp_project: Path
) -> None:
    """Acceptance 1: repair job → FakeIdentity repairer → re-verify → pass."""
    entity = _add_elena(store)
    shot_id = store.add_shot("3.1", [entity], "close")
    with JobQueue(tmp_project) as queue:
        backend = DriftingBackend(FakeBackend(store.blobs), drift_frames=LOCALIZED_FRAMES)
        orchestrator = _orchestrator(store, queue, backend, (SyntheticIdentityRepairer(),))
        orchestrator.plan_shots([shot_id])
        report = orchestrator.run_batch()

        assert report.needs_human == [] and report.failed_jobs == []
        assert report.repaired == 1

        takes = store.takes_for_shot(shot_id)
        # identity is not repair_first: steps 1-3 exhaust, THEN the repair lands
        assert [t.manifest["attempt"] for t in takes] == [1, 2, 3, 3]
        original, repaired = takes[2], takes[3]

        provenance = repaired.manifest["repair"]
        assert isinstance(provenance, dict)
        assert provenance["repaired_from"] == original.take_id
        assert provenance["repairer_id"] == "synthetic-face-restore-v1"
        assert provenance["spans"] == [[32 - LOCALIZED_FRAMES, 32]]
        params_hash = provenance["params_hash"]
        assert isinstance(params_hash, str) and params_hash

        # the repaired take was re-verified exactly like any take, and passes
        assert store.verdicts_for_take(repaired.take_id)[-1].classification == "pass"
        repaired_clip = decode_clip(store.blobs.get(repaired.output_blob))
        assert all(f.faces == repaired_clip.frames[0].faces for f in repaired_clip.frames)

        # I3: the original take is untouched — no repair block, verdict history
        # unchanged, drifted bytes still drifted
        reread = store.take(original.take_id)
        assert "repair" not in reread.manifest
        classifications = [v.classification for v in store.verdicts_for_take(original.take_id)]
        assert classifications == ["repairable"]
        original_clip = decode_clip(store.blobs.get(reread.output_blob))
        assert original_clip.frames[-1].faces != original_clip.frames[0].faces


def test_widespread_fault_skips_repair_and_needs_human(
    store: WorldStore, tmp_project: Path
) -> None:
    """Acceptance 2: span-localization gate blocks repair; ladder exhausts."""
    entity = _add_elena(store)
    shot_id = store.add_shot("3.2", [entity], "close")
    with JobQueue(tmp_project) as queue:
        backend = DriftingBackend(FakeBackend(store.blobs), drift_frames=WIDESPREAD_FRAMES)
        orchestrator = _orchestrator(store, queue, backend, (SyntheticIdentityRepairer(),))
        orchestrator.plan_shots([shot_id])
        report = orchestrator.run_batch()

        assert report.needs_human == [shot_id]
        assert report.repaired == 0
        assert all(job.kind != "repair" for job in queue.jobs_for_shot(shot_id))

        takes = store.takes_for_shot(shot_id)
        assert len(takes) == 3  # the full re-roll ladder ran anyway
        last = store.verdicts_for_take(takes[-1].take_id)[-1]
        assert last.classification == "fail"
        assert last.diagnosis.startswith("needs_human:")
        assert "ladder:" in last.diagnosis


def test_color_fault_repairs_before_reroll(store: WorldStore, tmp_project: Path) -> None:
    """Acceptance 3: repair_first fires the color repair before any re-roll."""
    entity = _add_alley(store)
    shot_id = store.add_shot("4.1", [entity], "wide")
    with JobQueue(tmp_project) as queue:
        backend = ColorFaultBackend(FakeBackend(store.blobs), CANON_COLOR, SHIFT_COLOR, COLOR_SPAN)
        orchestrator = _orchestrator(store, queue, backend, (SyntheticColorRepairer(),))
        orchestrator.plan_shots([shot_id])
        report = orchestrator.run_batch()

        assert report.needs_human == [] and report.failed_jobs == []
        assert report.repaired == 1

        # ONE render only: the repair pre-empted the re-roll (repair_first)
        kinds = [job.kind for job in queue.jobs_for_shot(shot_id)]
        assert kinds == ["generate", "verify", "repair", "verify"]

        takes = store.takes_for_shot(shot_id)
        assert len(takes) == 2
        provenance = takes[1].manifest["repair"]
        assert isinstance(provenance, dict)
        assert provenance["repairer_id"] == "synthetic-color-match-v1"
        assert store.verdicts_for_take(takes[1].take_id)[-1].classification == "pass"
        repaired_clip = decode_clip(store.blobs.get(takes[1].output_blob))
        assert all(frame.base_color == CANON_COLOR for frame in repaired_clip.frames)


def test_color_repair_minutes_count_against_the_budget(
    store: WorldStore, tmp_project: Path
) -> None:
    """Acceptance 3: budget accounting includes repair minutes; exhaustion path."""
    entity = _add_alley(store)
    shot_id = store.add_shot("4.2", [entity], "wide")
    with JobQueue(tmp_project) as queue:
        backend = ColorFaultBackend(FakeBackend(store.blobs), CANON_COLOR, SHIFT_COLOR, COLOR_SPAN)
        # 2.0 gpu-minutes: 2 renders (30s) + 2 stuck repairs (30s) exhaust it
        budgets = Budgets(max_attempts=3, max_gpu_minutes=2.0)
        orchestrator = _orchestrator(
            store, queue, backend, (_StuckColorRepairer(gpu_seconds=30.0),), budgets=budgets
        )
        orchestrator.plan_shots([shot_id])
        report = orchestrator.run_batch()

        assert report.needs_human == [shot_id]
        repair_jobs = [job for job in queue.jobs_for_shot(shot_id) if job.kind == "repair"]
        assert len(repair_jobs) == 2  # once per attempt, never a repair loop
        assert [job.gpu_seconds for job in repair_jobs] == [30.0, 30.0]

        takes = store.takes_for_shot(shot_id)
        last = store.verdicts_for_take(takes[-1].take_id)[-1]
        assert last.classification == "fail"
        assert last.diagnosis.startswith("needs_human:")
        assert "color repair" in last.diagnosis  # full ladder history in diagnosis
        budget = last.scores["budget"]
        assert isinstance(budget, dict)
        assert budget["gpu_minutes"] == 2.0  # 60s rendered + 60s repaired
