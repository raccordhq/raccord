"""comfyui_raccord node tests (M10 acceptance 2–4): thin wrappers, fakes only."""

import importlib.util
import json
import sys
from io import BytesIO, StringIO
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from rich.console import Console

import comfyui_raccord
from comfyui_raccord import convert
from comfyui_raccord.nodes import (
    RaccordCompileShot,
    RaccordContract,
    RaccordLint,
    RaccordPersistTake,
    RaccordProject,
)
from raccord.adapters.fake_backend import (
    FAKE_CHECKPOINT_HASH,
    FAKE_CHECKPOINT_NAME,
    FAKE_FAMILY,
)
from raccord.api import Project, RaccordError
from raccord.lint.models import Box
from raccord.orchestrate.queue import JobQueue
from raccord.orchestrate.scheduler import Budgets, Orchestrator
from raccord.world.store import WorldStore
from tests.api.conftest import init_project
from tests.comfyui.fakes import FixtureRenderBackend, FixtureVerifier
from tests.lint.fixtures import FaceSpec, FixtureVideo, FrameSpec
from tests.lint.worldbuild import add_character
from tests.world.fakes import character_descriptor

# -- acceptance 2: imports cleanly, no ComfyUI, no torch ---------------------------


def test_package_imports_without_comfyui_or_torch() -> None:
    """The node pack loaded at collection time with neither installed."""
    assert "torch" not in sys.modules
    assert "comfy" not in sys.modules
    expected = {
        "RaccordProject",
        "RaccordCompileShot",
        "RaccordContract",
        "RaccordLint",
        "RaccordPersistTake",
    }
    assert set(comfyui_raccord.NODE_CLASS_MAPPINGS) == expected
    assert set(comfyui_raccord.NODE_DISPLAY_NAME_MAPPINGS) == expected
    for cls in comfyui_raccord.NODE_CLASS_MAPPINGS.values():
        assert isinstance(cls.INPUT_TYPES(), dict)
        assert cls.RETURN_TYPES
        assert callable(getattr(cls(), cls.FUNCTION))


# -- fixtures -------------------------------------------------------------------


def _png(rgb: tuple[int, int, int]) -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (8, 8), rgb).save(buffer, format="PNG")
    return buffer.getvalue()


def _seed_png_project(root: Path) -> str:
    """A project whose reference pack is REAL decodable PNGs (node IMAGE path)."""
    init_project(root)
    with WorldStore(root) as store:
        elena = store.create_entity("Elena", character_descriptor())
        state = store.state_id(elena, "default")
        store.add_reference(elena, state, _png((200, 40, 40)), "front")
        store.add_reference(elena, state, _png((40, 40, 200)), "detail")
        return store.add_shot("1.1", [elena], "close")


def _open(root: Path) -> Project:
    (project,) = RaccordProject().open(str(root))
    return project


# -- RaccordProject ----------------------------------------------------------------


def test_project_node_opens_a_handle(tmp_path: Path) -> None:
    root = tmp_path / "project"
    init_project(root)
    project = _open(root)
    assert project.family == FAKE_FAMILY
    assert project.root == root


def test_project_node_rejects_uninitialized_paths(tmp_path: Path) -> None:
    with pytest.raises(RaccordError, match="not a raccord project"):
        RaccordProject().open(str(tmp_path))


# -- RaccordCompileShot: acceptance 3 (byte-stable outputs) --------------------------


def test_compile_shot_node_outputs_are_byte_stable(tmp_path: Path) -> None:
    root = tmp_path / "project"
    shot_id = _seed_png_project(root)
    project = _open(root)
    node = RaccordCompileShot()

    first = node.compile(project, shot_id, attempt=1)
    second = node.compile(project, shot_id, attempt=1)

    positive, negative, references, lora_specs, seed, chain = first
    assert (positive, negative, lora_specs, seed) == (second[0], second[1], second[3], second[4])
    assert isinstance(references, np.ndarray)  # torch absent: numpy batch
    assert isinstance(second[2], np.ndarray)
    assert np.array_equal(references, second[2])
    assert chain is None and second[5] is None  # unchained shot

    # the outputs are the compiler's, not authored (I6)
    assert "camera:" in positive
    assert negative  # family negative block
    pins = json.loads(lora_specs)
    assert {pin["name"] for pin in pins} >= {FAKE_CHECKPOINT_NAME}
    assert isinstance(seed, int)
    assert references.shape[0] == 2 and references.shape[-1] == 3  # both PNG refs decoded


# -- RaccordContract -----------------------------------------------------------------


def test_contract_node_previews_obligations(tmp_path: Path) -> None:
    root = tmp_path / "project"
    shot_id = _seed_png_project(root)
    (text,) = RaccordContract().preview(_open(root), shot_id)
    assert text.startswith("Continuity contract")
    assert "[identity]" in text and "[appearance]" in text


# -- RaccordLint: acceptance 4 (drift fixture parity, single code path) ---------------

_DRIFT_FRAMES = 6
_CLIP_FRAMES = 32


def _drift_video() -> FixtureVideo:
    """32 frames; the last 6 drift 'elena' far past the identity threshold."""
    face = Box(10, 10, 30, 40)
    steady = FrameSpec(base_color=(60, 60, 60), faces=(FaceSpec("elena", face, drift=0.0),))
    drifted = FrameSpec(base_color=(60, 60, 60), faces=(FaceSpec("elena", face, drift=0.9),))
    return FixtureVideo([steady] * (_CLIP_FRAMES - _DRIFT_FRAMES) + [drifted] * _DRIFT_FRAMES)


def test_lint_node_matches_the_pipeline_classification(tmp_path: Path) -> None:
    """Acceptance 4: same drift fixture, same classification, ONE code path."""
    root = tmp_path / "project"
    init_project(root)
    video = _drift_video()
    with WorldStore(root) as store:
        elena, _ = add_character(store, "Elena", "elena")
        store.register_model(FAKE_FAMILY, "checkpoint", FAKE_CHECKPOINT_NAME, FAKE_CHECKPOINT_HASH)
        shot_id = store.add_shot("1.1", [elena], "close")

    with WorldStore(root) as store, JobQueue(root) as queue:
        verifier = FixtureVerifier(store)
        orchestrator = Orchestrator(
            store,
            queue,
            FixtureRenderBackend(video),
            verifier,
            project_id="proj-node-parity",
            family=FAKE_FAMILY,
            budgets=Budgets(max_attempts=1),
            console=Console(file=StringIO(), width=120),
        )
        orchestrator.plan_shots([shot_id])
        orchestrator.run_batch()
        take = store.takes_for_shot(shot_id)[-1]
        record = store.verdicts_for_take(take.take_id)[0]
        assert record.classification == "repairable"
        assert verifier.frames_calls == 1
        checks = record.scores["checks"]
        assert isinstance(checks, list)
        pipeline_scores: list[float] = []
        for item in checks:
            assert isinstance(item, dict)
            value = item["score"]
            assert isinstance(value, int | float)
            pipeline_scores.append(float(value))

        # node path: SAME verifier instance, frames through the IMAGE convention
        classification, score, diagnosis = RaccordLint().lint(
            _open(root),
            shot_id,
            convert.frames_to_image_batch(video.render()),
            verifier=verifier,
        )
        assert classification == record.classification
        assert verifier.frames_calls == 2  # both doors ran verify_frames — literally one path
        assert score == pytest.approx(min(pipeline_scores))  # worst check score, both paths
        assert "identity drift" in diagnosis


def test_lint_node_without_a_frame_verifier_says_why(tmp_path: Path) -> None:
    root = tmp_path / "project"
    shot_id = _seed_png_project(root)
    frames = convert.frames_to_image_batch([np.zeros((8, 8, 3), dtype=np.uint8)])
    with pytest.raises(RaccordError, match="frames-first"):
        RaccordLint().lint(_open(root), shot_id, frames)


# -- RaccordPersistTake ---------------------------------------------------------------


def test_persist_node_round_trips_a_video_file(tmp_path: Path) -> None:
    root = tmp_path / "project"
    shot_id = _seed_png_project(root)
    clip = tmp_path / "render.mp4"
    clip.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"external-render-bytes")
    (take_id,) = RaccordPersistTake().persist(
        _open(root), shot_id, video_path=str(clip), source="comfyui"
    )
    with WorldStore(root) as store:
        record = store.take(take_id)
    assert record.shot_id == shot_id
    assert record.manifest["external"] == {"source": "comfyui"}


def test_persist_node_needs_an_input(tmp_path: Path) -> None:
    root = tmp_path / "project"
    shot_id = _seed_png_project(root)
    with pytest.raises(RaccordError, match="video_path or frames"):
        RaccordPersistTake().persist(_open(root), shot_id)


@pytest.mark.skipif(
    importlib.util.find_spec("imageio") is not None,
    reason="imageio installed: the frames route encodes instead of refusing",
)
def test_persist_node_frames_route_needs_the_ml_extra(tmp_path: Path) -> None:
    """Without imageio the frames route refuses with a pointer, never corrupts."""
    root = tmp_path / "project"
    shot_id = _seed_png_project(root)
    frames = convert.frames_to_image_batch([np.zeros((8, 8, 3), dtype=np.uint8)])
    with pytest.raises(RuntimeError, match=r"\[ml\] extra"):
        RaccordPersistTake().persist(_open(root), shot_id, frames=frames)


# -- convert round-trips ----------------------------------------------------------------


def test_image_batch_round_trip_is_lossless() -> None:
    frames = [
        np.arange(8 * 8 * 3, dtype=np.uint8).reshape(8, 8, 3),
        np.full((8, 8, 3), 255, dtype=np.uint8),
    ]
    batch = convert.frames_to_image_batch(frames)
    back = convert.image_batch_to_frames(batch)
    assert len(back) == 2
    for original, restored in zip(frames, back, strict=True):
        assert np.array_equal(original, restored)


def test_image_bytes_to_frame_rejects_non_images() -> None:
    assert convert.image_bytes_to_frame(b'[{"not": "an image"}]') is None
    frame = convert.image_bytes_to_frame(_png((10, 20, 30)))
    assert frame is not None and frame.shape == (8, 8, 3)
    assert tuple(frame[0, 0]) == (10, 20, 30)
