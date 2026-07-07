"""Fixtures for the daemon tests: fixture project, facade, app factory."""

from io import StringIO
from pathlib import Path

import pytest
from pydantic import JsonValue
from rich.console import Console

from raccord.adapters.fake_backend import (
    FAKE_CHECKPOINT_HASH,
    FAKE_CHECKPOINT_NAME,
    FAKE_FAMILY,
    FakeBackend,
    SyntheticFrameExtractor,
)
from raccord.lint.synthetic import SyntheticVerifier, synthetic_embedders, tail_scorer_for
from raccord.orchestrate.ports import Repairer
from raccord.orchestrate.queue import JobQueue
from raccord.orchestrate.scheduler import Orchestrator
from raccord.repair.synthetic import SyntheticColorRepairer, SyntheticIdentityRepairer
from raccord.ui.facade import OnProgress, OrchestratorFacade
from raccord.world.rules import LightingContinuity
from raccord.world.store import WorldStore
from tests.orchestrate.fakes import AdapterRenderBackend
from tests.world.fakes import character_descriptor

PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"synthetic-reference-image"
MP4_BYTES = b"\x00\x00\x00\x18ftypmp42" + bytes(range(256)) * 4  # 1048 bytes

IDENTITY_CURVE: list[JsonValue] = [1.0, 0.9, None, 0.2, 0.1]
FAILING_SPANS: list[JsonValue] = [[3, 5]]


def make_facade(root: Path, repairers: tuple[Repairer, ...] | None = None) -> OrchestratorFacade:
    """A facade over the fake pipeline, mirroring the CLI's wiring."""
    wired: tuple[Repairer, ...] = (
        repairers
        if repairers is not None
        else (SyntheticIdentityRepairer(), SyntheticColorRepairer())
    )

    def factory(store: WorldStore, queue: JobQueue, on_progress: OnProgress) -> Orchestrator:
        return Orchestrator(
            store,
            queue,
            AdapterRenderBackend(FakeBackend(store.blobs)),
            SyntheticVerifier(store),
            project_id="proj-test",
            family=FAKE_FAMILY,
            frame_extractor=SyntheticFrameExtractor(),
            frame_scorer_factory=tail_scorer_for,
            repairers=wired,
            console=Console(file=StringIO(), width=120),
            on_progress=on_progress,
        )

    return OrchestratorFacade(root, factory, family=FAKE_FAMILY, repairers=wired, poll_seconds=0.05)


def seed_fixture_project(root: Path) -> dict[str, str]:
    """Handcrafted takes/verdicts covering every dashboard classification.

    Scene 1 carries a strict LightingContinuity rule so color obligations
    compile WITH provenance (M6), and Elena switches state at 1.3.
    """
    ids: dict[str, str] = {}
    with WorldStore(root) as store:
        elena = store.create_entity("Elena", character_descriptor())
        state = store.state_id(elena, "default")
        ref = store.add_reference(elena, state, PNG_BYTES, "front")
        rain = store.add_state(elena, "rain-soaked")
        store.add_reference(elena, rain, PNG_BYTES + b"-rain", "front")
        store.switch_state_at("1.3", elena, rain)
        rule_id = store.add_typed_rule(
            LightingContinuity.model_validate({"scene": 1, "tolerance_profile": "strict"})
        )
        ids["entity"] = elena
        ids["state"] = state
        ids["ref_blob"] = ref.sha256
        ids["rule"] = rule_id

        def add_take(
            pos: str, classification: str, scores: dict[str, JsonValue], diagnosis: str = ""
        ) -> tuple[str, str]:
            shot_id = store.add_shot(pos, [elena], "close")
            manifest: dict[str, JsonValue] = {"attempt": 1, "gpu_seconds": 60.0}
            take_id = store.record_take(shot_id, manifest, MP4_BYTES)
            store.record_verdict(take_id, classification, scores, diagnosis)  # type: ignore[arg-type]
            return shot_id, take_id

        passing_scores: dict[str, JsonValue] = {
            "checks": [
                {
                    "check_id": "identity",
                    "subject_id": f"{elena}/{state}",
                    "score": 0.95,
                    "curve": [0.95, 0.95, 0.95],
                    "failing_spans": [],
                    "diagnosis": "",
                }
            ]
        }
        failing_scores: dict[str, JsonValue] = {
            "checks": [
                {
                    "check_id": "identity",
                    "subject_id": f"{elena}/{state}",
                    "score": 0.4,
                    "curve": IDENTITY_CURVE,
                    "failing_spans": FAILING_SPANS,
                    "diagnosis": "identity drift from frame 3",
                }
            ]
        }
        ids["shot_pass"], ids["take_pass"] = add_take("1.1", "pass", passing_scores)
        ids["shot_bad"], ids["take_bad"] = add_take(
            "1.2", "repairable", failing_scores, "identity drift"
        )
        ids["shot_human"], ids["take_human"] = add_take(
            "1.4", "fail", {}, "needs_human: budget spent"
        )
        ids["shot_unrendered"] = store.add_shot("1.5", [elena], "close")
    return ids


def seed_renderable_project(root: Path) -> str:
    """A minimal project the fake backend renders to a passing verdict."""
    with WorldStore(root) as store:
        elena = store.create_entity("Elena", character_descriptor())
        state = store.state_id(elena, "default")
        store.add_reference(elena, state, b"drift-elena-front", "front")
        store.add_reference(elena, state, b"drift-elena-detail-43", "detail")
        store.compute_embeddings(state, synthetic_embedders())
        store.register_model(FAKE_FAMILY, "checkpoint", FAKE_CHECKPOINT_NAME, FAKE_CHECKPOINT_HASH)
        return store.add_shot("1.1", [elena], "close")


@pytest.fixture()
def ui_project(tmp_path: Path) -> Path:
    root = tmp_path / "project"
    root.mkdir()
    return root
