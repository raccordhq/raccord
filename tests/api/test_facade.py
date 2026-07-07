"""Direct tests of the raccord.api facade on fixture projects (M10 acceptance 1)."""

from io import StringIO
from pathlib import Path

import numpy as np
import pytest
from rich.console import Console

from raccord import api
from raccord.adapters.fake_backend import FAKE_FAMILY, FakeBackend
from raccord.compile.bundle import bundle_hash
from raccord.core.errors import NotFoundError, RaccordError
from raccord.lint.models import ContractView, Verdict
from raccord.lint.synthetic import SyntheticVerifier, synthetic_embedders
from raccord.orchestrate.queue import JobQueue
from raccord.orchestrate.scheduler import Budgets, Orchestrator
from raccord.world.store import WorldStore
from tests.api.conftest import seed_renderable_shot
from tests.orchestrate.fakes import DriftingBackend
from tests.world.fakes import character_descriptor

# -- open_project ---------------------------------------------------------------


def test_open_project_requires_an_initialized_project(tmp_path: Path) -> None:
    with pytest.raises(RaccordError, match="not a raccord project"):
        api.open_project(tmp_path)


def test_open_project_rejects_unknown_and_unwired_backends(api_project: Path) -> None:
    with pytest.raises(RaccordError, match="unknown backend"):
        api.open_project(api_project, backend="warp-drive")
    with pytest.raises(RaccordError, match="comfyui"):
        api.open_project(api_project, backend="comfyui")


def test_open_project_resolves_family_and_config(api_project: Path) -> None:
    project = api.open_project(api_project)
    assert project.backend == "fake"
    assert project.family == FAKE_FAMILY
    assert project.config.project_id
    assert project.root == api_project


# -- compile_shot / shot_contract ----------------------------------------------


def test_compile_shot_is_deterministic(api_project: Path) -> None:
    shot_id = seed_renderable_shot(api_project)
    project = api.open_project(api_project)
    bundle_a, contract_a = api.compile_shot(project, shot_id, attempt=1)
    bundle_b, contract_b = api.compile_shot(project, shot_id, attempt=1)
    assert bundle_a == bundle_b
    assert bundle_hash(bundle_a) == bundle_hash(bundle_b)
    assert contract_a == contract_b
    assert contract_a.obligations


def test_compile_shot_attempt_moves_the_seed_only(api_project: Path) -> None:
    shot_id = seed_renderable_shot(api_project)
    project = api.open_project(api_project)
    bundle_0, _ = api.compile_shot(project, shot_id, attempt=0)
    bundle_1, _ = api.compile_shot(project, shot_id, attempt=1)
    assert bundle_0.seed != bundle_1.seed
    assert bundle_0.identity_blocks == bundle_1.identity_blocks
    assert bundle_0.references == bundle_1.references


def test_compile_shot_matches_the_pipeline_bundle(api_project: Path) -> None:
    """The node/API compile path and the render pipeline share one compiler (I2)."""
    shot_id = seed_renderable_shot(api_project)
    project = api.open_project(api_project)
    api.enqueue_render(project, "*")
    api.run_pending(project)
    with WorldStore(api_project) as store:
        take = store.takes_for_shot(shot_id)[-1]
    bundle, _ = api.compile_shot(project, shot_id, attempt=1)
    assert bundle_hash(bundle) == take.manifest["bundle_hash"]


def test_compile_shot_unknown_shot(api_project: Path) -> None:
    project = api.open_project(api_project)
    with pytest.raises(NotFoundError):
        api.compile_shot(project, "no-such-shot")


def test_shot_contract_thresholds_come_from_calibration(api_project: Path) -> None:
    shot_id = seed_renderable_shot(api_project)
    project = api.open_project(api_project)
    contract = api.shot_contract(project, shot_id)
    thresholds = api.calibrated_thresholds(project)
    identity = [ob for ob in contract.obligations if ob.check_id == "identity"]
    assert identity and identity[0].threshold == thresholds["identity"]


# -- world_at --------------------------------------------------------------------


def test_world_at_resolves_states_by_story_position(api_project: Path) -> None:
    with WorldStore(api_project) as store:
        entity = store.create_entity("Mara", character_descriptor())
        store.add_reference(entity, store.state_id(entity, "default"), b"mara-front", "front")
        soaked = store.add_state(entity, "rain-soaked")
        store.switch_state_at("2.1", entity, soaked)
    project = api.open_project(api_project)
    before = api.world_at(project, "1.9")
    after = api.world_at(project, "2.1")
    mara_before = next(e for e in before.entities if e.name == "Mara")
    mara_after = next(e for e in after.entities if e.name == "Mara")
    assert mara_before.active_state().name == "default"
    assert mara_after.active_state().name == "rain-soaked"


# -- render queue -----------------------------------------------------------------


def test_enqueue_render_and_run_pending_render_and_verify(api_project: Path) -> None:
    shot_id = seed_renderable_shot(api_project)
    project = api.open_project(api_project)
    planned = api.enqueue_render(project, "*")
    assert set(planned) == {shot_id}
    report = api.run_pending(project)
    assert report.generated == 1 and report.verified == 1
    with WorldStore(api_project) as store:
        take = store.takes_for_shot(shot_id)[-1]
        verdicts = store.verdicts_for_take(take.take_id)
    assert verdicts[-1].classification == "pass"
    # queue drained: the next batch is a no-op
    empty = api.run_pending(project)
    assert empty.generated == 0 and empty.verified == 0


def test_enqueue_render_pattern_can_miss(api_project: Path) -> None:
    seed_renderable_shot(api_project)
    project = api.open_project(api_project)
    assert api.enqueue_render(project, "9.*") == {}


def test_enqueue_render_unknown_shot_id(api_project: Path) -> None:
    project = api.open_project(api_project)
    with pytest.raises(NotFoundError):
        api.enqueue_render(project, shot_ids=["no-such-shot"])


# -- lint_take ---------------------------------------------------------------------


def _drifted_pipeline_take(root: Path) -> tuple[str, str]:
    """Render one shot through the REAL pipeline with a drifting backend.

    Returns ``(take_id, linter_classification)`` — the classification the
    pipeline's verify phase recorded for the take (its first verdict; budget
    exhaustion appends a check-less ``fail`` on top with max_attempts=1).
    """
    shot_id = seed_renderable_shot(root)
    api.open_project(root)  # registers the fake checkpoint pin (I2)
    with WorldStore(root) as store:
        entity = store.entity_id("Elena")
        store.compute_embeddings(store.state_id(entity, "default"), synthetic_embedders())
    with WorldStore(root) as store, JobQueue(root) as queue:
        orchestrator = Orchestrator(
            store,
            queue,
            DriftingBackend(FakeBackend(store.blobs)),
            SyntheticVerifier(store),
            project_id="proj-api-drift",
            family=FAKE_FAMILY,
            budgets=Budgets(max_attempts=1),
            console=Console(file=StringIO(), width=120),
        )
        orchestrator.plan_shots([shot_id])
        orchestrator.run_batch()
        take = store.takes_for_shot(shot_id)[-1]
        first_verdict = store.verdicts_for_take(take.take_id)[0]
    return take.take_id, first_verdict.classification


def test_lint_take_matches_the_pipeline_verdict(api_project: Path) -> None:
    """Re-linting a stored take runs the pipeline's own verifier stack."""
    take_id, pipeline_classification = _drifted_pipeline_take(api_project)
    assert pipeline_classification == "repairable"
    project = api.open_project(api_project)
    verdict = api.lint_take(project, take_id)
    assert verdict.classification == pipeline_classification


def test_lint_take_rejects_mixed_modes(api_project: Path) -> None:
    project = api.open_project(api_project)
    with pytest.raises(RaccordError, match="EITHER"):
        api.lint_take(project, "some-take", shot_id="some-shot")
    with pytest.raises(RaccordError, match="shot_id and frames"):
        api.lint_take(project)


def test_lint_frames_needs_a_frame_verifier(api_project: Path) -> None:
    shot_id = seed_renderable_shot(api_project)
    project = api.open_project(api_project)
    with pytest.raises(RaccordError, match="frames-first"):
        api.lint_take(project, shot_id=shot_id, frames=[])


class _SpyFrameVerifier:
    """Records what the facade hands it; returns a fixed verdict."""

    def __init__(self) -> None:
        self.contracts: list[ContractView] = []
        self.frame_counts: list[int] = []

    def verify_frames(self, frames: object, contract: ContractView) -> Verdict:
        assert isinstance(frames, list)
        self.frame_counts.append(len(frames))
        self.contracts.append(contract)
        return Verdict(classification="pass", per_check=(), unchecked=(), diagnosis="spy verdict")


def test_lint_frames_routes_contract_and_frames_to_the_verifier(api_project: Path) -> None:
    shot_id = seed_renderable_shot(api_project)
    project = api.open_project(api_project)
    spy = _SpyFrameVerifier()
    frames = [np.zeros((4, 4, 3), dtype=np.uint8)] * 3
    verdict = api.lint_take(project, shot_id=shot_id, frames=frames, verifier=spy)
    assert verdict.diagnosis == "spy verdict"
    assert spy.frame_counts == [3]
    expected = api.shot_contract(project, shot_id)
    assert spy.contracts[0] == expected


def test_enqueue_repair_runs_the_ladder_4_path(api_project: Path) -> None:
    """A repairable take repairs through the facade and re-verifies clean."""
    take_id, _ = _drifted_pipeline_take(api_project)
    project = api.open_project(api_project)
    request = api.enqueue_repair(project, take_id)
    assert request.kind == "identity"
    report = api.run_pending(project)
    assert report.repaired == 1 and report.verified == 1
    with WorldStore(api_project) as store:
        take = store.take(take_id)
        repaired = store.takes_for_shot(take.shot_id)[-1]
        verdict = store.verdicts_for_take(repaired.take_id)[-1]
    assert repaired.take_id != take_id  # a NEW immutable take (I3)
    assert isinstance(repaired.manifest["repair"], dict)
    assert verdict.classification in ("pass", "pass_with_warnings")


# -- feedback ---------------------------------------------------------------------


def _rendered_take(root: Path) -> str:
    shot_id = seed_renderable_shot(root)
    project = api.open_project(root)
    api.enqueue_render(project, "*")
    api.run_pending(project)
    with WorldStore(root) as store:
        return store.takes_for_shot(shot_id)[-1].take_id


def test_accept_and_override_record_feedback(api_project: Path) -> None:
    take_id = _rendered_take(api_project)
    project = api.open_project(api_project)
    accepted = api.accept_take(project, take_id, "looks right")
    overridden = api.override_take(project, take_id, "artistic call")
    with WorldStore(api_project) as store:
        feedback = store.feedback_for_verdict(accepted.verdict_id)
    assert overridden.verdict_id == accepted.verdict_id
    assert [item.action for item in feedback] == ["accept", "accept"]
    assert feedback[0].note == "looks right"
    assert feedback[1].note == "override: artistic call"


# -- rerender & round-trip ----------------------------------------------------------


def test_rerender_take_reproduces_bit_for_bit(api_project: Path) -> None:
    take_id = _rendered_take(api_project)
    project = api.open_project(api_project)
    result = api.rerender_take(project, take_id)
    with WorldStore(api_project) as store:
        original = store.take(take_id)
        rerendered = store.take(result.take_id)
    assert result.take_id != take_id
    assert result.bundle_hash == original.manifest["bundle_hash"]
    assert rerendered.output_blob == original.output_blob  # byte-identical clip (I2)
    assert rerendered.manifest["rerender_of"] == take_id


def test_persist_take_round_trips_external_renders(api_project: Path) -> None:
    take_id = _rendered_take(api_project)
    project = api.open_project(api_project)
    with WorldStore(api_project) as store:
        source = store.take(take_id)
        shot_id = source.shot_id
    clip = api.blob_bytes(project, source.output_blob.sha256)
    persisted = api.persist_take(project, shot_id, clip, source="comfyui")
    with WorldStore(api_project) as store:
        record = store.take(persisted)
    assert record.manifest["external"] == {"source": "comfyui"}
    assert record.manifest["world_version"]  # lint_take can resolve it later
    # the persisted take verifies through the same lint path as pipeline takes
    verdict = api.lint_take(project, persisted)
    assert verdict.classification == api.lint_take(project, take_id).classification
    # external takes carry no bundle: reproduction must refuse, not lie
    with pytest.raises(RaccordError, match="external"):
        api.rerender_take(project, persisted)
