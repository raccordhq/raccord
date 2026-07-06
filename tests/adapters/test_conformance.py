"""M8 adapter conformance suite: what every BackendAdapter must satisfy.

Parametrized over the ComfyUI families on fake clients (wan2.x, ltx2,
hunyuan). A new backend joins the suite by appending an :class:`AdapterCase`
— every test below must pass unchanged, because the orchestrator and the
manifest builder assume exactly these behaviors.
"""

from dataclasses import dataclass

import pytest
from pydantic import JsonValue

from raccord.adapters.comfyui import ComfyUIAdapter
from raccord.adapters.ports import BackendAdapter
from raccord.compile.bundle import build_manifest, bundle_hash, compile_bundle
from raccord.compile.defaults import load_family_defaults
from raccord.compile.models import ChainFrame, ConditioningBundle
from raccord.core.ids import BlobRef
from raccord.core.storypos import StoryPos
from raccord.world.shots import Shot
from tests.adapters.fakes import FakeComfyClient
from tests.compile.fakes import (
    checkpoint_row,
    entity_snapshot,
    lora_row,
    make_shot,
    ref_hash,
    snapshot_for,
)
from tests.world.fakes import character_descriptor

FAMILIES = ("wan2.x", "ltx2", "hunyuan")


@dataclass(frozen=True, slots=True)
class AdapterCase:
    """One backend under conformance: how to build it and its bundles."""

    family: str

    def adapter(self) -> BackendAdapter:
        return ComfyUIAdapter(
            FakeComfyClient(),
            family=self.family,
            pinned=(
                checkpoint_row(family=self.family),
                lora_row("e1", family=self.family),
            ),
        )

    def shot(self) -> Shot:
        return make_shot(["e1"], StoryPos(4, 2))

    def bundle(self) -> ConditioningBundle:
        elena = entity_snapshot(
            "e1",
            "Elena",
            character_descriptor(),
            [
                (ref_hash("front"), "front"),
                (ref_hash("detail"), "detail"),
                (ref_hash("full"), "full_body"),
            ],
        )
        defaults = load_family_defaults(self.family)
        return compile_bundle(
            project_id="demo",
            shot=self.shot(),
            world=snapshot_for([elena], StoryPos(4, 2)),
            profile=defaults.capabilities,
            defaults=defaults,
            registry=(
                checkpoint_row(family=self.family),
                lora_row("e1", family=self.family),
            ),
            attempt=0,
        )


@pytest.fixture(params=FAMILIES)
def case(request: pytest.FixtureRequest) -> AdapterCase:
    return AdapterCase(family=request.param)


def _walk(node: JsonValue) -> list[JsonValue]:
    """Every scalar value reachable in a graph, depth-first."""
    if isinstance(node, list):
        return [leaf for item in node for leaf in _walk(item)]
    if isinstance(node, dict):
        return [leaf for value in node.values() for leaf in _walk(value)]
    return [node]


def _strings(node: JsonValue) -> list[str]:
    return [leaf for leaf in _walk(node) if isinstance(leaf, str)]


def test_capabilities_sanity(case: AdapterCase) -> None:
    profile = case.adapter().capabilities()
    assert profile == load_family_defaults(case.family).capabilities
    assert profile.reference_budget >= 1
    assert profile.max_frames >= 1
    assert profile.native_res[0] > 0 and profile.native_res[1] > 0
    # data agreement: i2v capability and i2v template must say the same thing
    defaults = load_family_defaults(case.family)
    assert profile.supports_i2v == (defaults.i2v_template is not None)


def test_lower_injects_every_bundle_field(case: AdapterCase) -> None:
    bundle = case.bundle()
    graph = case.adapter().lower(bundle).graph
    leaves = _walk(graph)
    strings = _strings(graph)

    for block in (*bundle.identity_blocks, bundle.motion_block, bundle.negative_block):
        assert any(block in s for s in strings), f"missing text: {block!r}"
    sampler = bundle.sampler_params
    for value in (
        bundle.seed,
        sampler.steps,
        sampler.cfg,
        sampler.sampler_name,
        sampler.scheduler,
        sampler.width,
        sampler.height,
        sampler.frames,
    ):
        assert value in leaves, f"missing sampler value: {value!r}"
    for pin in bundle.adapters:
        if pin.role == "checkpoint":
            assert pin.name in leaves and pin.content_hash in leaves
        else:
            assert any(
                isinstance(item, dict) and item.get("content_hash") == pin.content_hash
                for node in _lists(graph)
                for item in node
            ), f"missing adapter pin: {pin.name!r}"
    for ref in bundle.references:
        assert ref.sha256 in leaves, f"missing reference: {ref.sha256}"


def _lists(node: JsonValue) -> list[list[JsonValue]]:
    if isinstance(node, list):
        return [node, *(inner for item in node for inner in _lists(item))]
    if isinstance(node, dict):
        return [inner for value in node.values() for inner in _lists(value)]
    return []


def test_reference_budget_respected(case: AdapterCase) -> None:
    bundle = case.bundle()
    budget = case.adapter().capabilities().reference_budget
    assert len(bundle.references) == min(3, budget)


def test_no_placeholder_left_in_lowered_graph(case: AdapterCase) -> None:
    job = case.adapter().lower(case.bundle())
    assert [s for s in _strings(job.graph) if s.startswith("$")] == []


def test_lower_is_deterministic(case: AdapterCase) -> None:
    adapter = case.adapter()
    bundle = case.bundle()
    assert adapter.lower(bundle).graph_hash == adapter.lower(bundle).graph_hash
    assert adapter.lower(bundle).bundle_hash == bundle_hash(bundle)


def test_submit_collect_round_trip(case: AdapterCase) -> None:
    adapter = case.adapter()
    job = adapter.lower(case.bundle())
    draft = adapter.collect(adapter.submit(job))
    assert draft.video_bytes
    assert draft.backend_graph_hash == job.graph_hash


def test_manifest_completeness(case: AdapterCase) -> None:
    adapter = case.adapter()
    bundle = case.bundle()
    job = adapter.lower(bundle)
    draft = adapter.collect(adapter.submit(job))
    manifest = build_manifest(
        case.shot(), bundle, job.template_id, job.template_version, draft.backend_graph_hash
    )
    assert set(manifest) == {
        "world_version",
        "shot_hash",
        "bundle_hash",
        "template_id",
        "template_version",
        "model_hashes",
        "seed",
        "sampler",
        "backend_graph_hash",
    }
    assert manifest["bundle_hash"] == bundle_hash(bundle)
    assert manifest["backend_graph_hash"] == job.graph_hash
    hashes = manifest["model_hashes"]
    assert isinstance(hashes, list)
    recorded = {entry["content_hash"] for entry in hashes if isinstance(entry, dict)}
    assert recorded == {pin.content_hash for pin in bundle.adapters}


def test_chain_frame_reaches_i2v_graph_when_supported(case: AdapterCase) -> None:
    adapter = case.adapter()
    if not adapter.capabilities().supports_i2v:
        pytest.skip(f"{case.family} is T2V-only; compile refuses chained shots (acceptance 3)")
    chained = case.bundle().model_copy(
        update={
            "chain_frame": ChainFrame(
                blob=BlobRef("c" * 64),
                source_take_id="take-parent",
                frame_offset_from_end=0,
                scored=True,
            )
        }
    )
    job = adapter.lower(chained)
    assert job.template_id != adapter.lower(case.bundle()).template_id
    assert "c" * 64 in _strings(job.graph)
