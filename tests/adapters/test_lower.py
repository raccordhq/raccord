"""Lowering bundles into ComfyUI workflow graphs."""

import pytest
from pydantic import JsonValue

from raccord.adapters.comfyui import ComfyUIAdapter
from raccord.compile.bundle import bundle_hash, compile_bundle
from raccord.compile.defaults import load_family_defaults
from raccord.compile.models import ConditioningBundle
from raccord.core.errors import RaccordError
from raccord.core.storypos import StoryPos
from tests.adapters.fakes import FakeComfyClient, ManualClock
from tests.compile.fakes import (
    checkpoint_row,
    entity_snapshot,
    lora_row,
    make_shot,
    ref_hash,
    snapshot_for,
)
from tests.world.fakes import character_descriptor

_PINNED = (checkpoint_row(), lora_row("e1", weight=0.8))


def _bundle() -> ConditioningBundle:
    pos = StoryPos(4, 2)
    elena = entity_snapshot("e1", "Elena", character_descriptor(), [(ref_hash("front"), "front")])
    defaults = load_family_defaults("wan2.x")
    return compile_bundle(
        project_id="demo",
        shot=make_shot(["e1"], pos),
        world=snapshot_for([elena], pos),
        profile=defaults.capabilities,
        defaults=defaults,
        registry=_PINNED,
        attempt=0,
    )


def _walk_strings(node: JsonValue) -> list[str]:
    if isinstance(node, str):
        return [node]
    if isinstance(node, list):
        return [s for item in node for s in _walk_strings(item)]
    if isinstance(node, dict):
        return [s for value in node.values() for s in _walk_strings(value)]
    return []


def test_lower_fills_every_placeholder() -> None:
    job = ComfyUIAdapter(FakeComfyClient(), pinned=_PINNED).lower(_bundle())
    leftover = [s for s in _walk_strings(job.graph) if s.startswith("$")]
    assert leftover == []


def test_lower_is_deterministic_and_hashes_match() -> None:
    adapter = ComfyUIAdapter(FakeComfyClient(), pinned=_PINNED)
    bundle = _bundle()
    job1 = adapter.lower(bundle)
    job2 = adapter.lower(bundle)
    assert job1.graph == job2.graph
    assert job1.graph_hash == job2.graph_hash
    assert job1.bundle_hash == bundle_hash(bundle)


def test_t2v_template_chosen_without_chain_frame() -> None:
    job = ComfyUIAdapter(FakeComfyClient(), pinned=_PINNED).lower(_bundle())
    assert job.template_id == "wan_t2v"
    assert job.template_version == 2


def _node_inputs(job_graph: dict[str, JsonValue], node_id: str) -> dict[str, JsonValue]:
    nodes = job_graph["nodes"]
    assert isinstance(nodes, dict)
    node = nodes[node_id]
    assert isinstance(node, dict)
    inputs = node["inputs"]
    assert isinstance(inputs, dict)
    return inputs


def test_bundle_values_land_in_graph() -> None:
    bundle = _bundle()
    job = ComfyUIAdapter(FakeComfyClient(), pinned=_PINNED).lower(bundle)

    sampler = _node_inputs(job.graph, "7")
    assert sampler["seed"] == bundle.seed
    assert sampler["steps"] == bundle.sampler_params.steps
    assert sampler["cfg"] == bundle.sampler_params.cfg

    assert _node_inputs(job.graph, "4")["loras"] == [
        {"name": "identity-lora", "role": "lora", "content_hash": "b" * 64, "weight": 0.8}
    ]
    assert _node_inputs(job.graph, "5")["blob_hashes"] == [ref_hash("front")]


def test_identity_conditioning_reaches_the_graph() -> None:
    """The whole point of passes 1-2: prompt/negative/model must survive
    lowering byte-for-byte — dropping them must fail loudly here."""
    bundle = _bundle()
    job = ComfyUIAdapter(FakeComfyClient(), pinned=_PINNED).lower(bundle)

    positive = _node_inputs(job.graph, "2")["text"]
    assert positive == "\n".join([*bundle.identity_blocks, bundle.motion_block])
    assert "Elena" in str(positive)
    assert "camera: push in (slow)" in str(positive)

    assert _node_inputs(job.graph, "3")["text"] == bundle.negative_block

    loader = _node_inputs(job.graph, "1")
    assert loader["unet_name"] == "wan-base"
    assert loader["weight_hash"] == "a" * 64


def test_foreign_family_bundle_rejected() -> None:
    alien = _bundle().model_copy(update={"model_family": "other-family"})
    with pytest.raises(RaccordError, match="other-family"):
        ComfyUIAdapter(FakeComfyClient(), pinned=_PINNED).lower(alien)


def test_capabilities_come_from_family_defaults() -> None:
    adapter = ComfyUIAdapter(FakeComfyClient(), pinned=_PINNED)
    assert adapter.capabilities() == load_family_defaults("wan2.x").capabilities


def test_collect_raises_on_backend_failure() -> None:
    client = FakeComfyClient(statuses=("running", "failed"))
    adapter = ComfyUIAdapter(client, pinned=_PINNED, sleep=lambda _s: None)
    handle = adapter.submit(adapter.lower(_bundle()))
    with pytest.raises(RaccordError, match="failed"):
        adapter.collect(handle)


def test_collect_times_out_on_wallclock_not_poll_count() -> None:
    clock = ManualClock()
    client = FakeComfyClient(statuses=("running",))  # never finishes
    adapter = ComfyUIAdapter(
        client,
        pinned=_PINNED,
        poll_interval_s=60.0,
        timeout_s=300.0,
        sleep=clock.sleep,
        clock=clock.clock,
    )
    handle = adapter.submit(adapter.lower(_bundle()))
    with pytest.raises(RaccordError, match="did not finish within"):
        adapter.collect(handle)
    assert clock.now <= 360.0  # bounded by the wall clock, not 100k polls


def test_collect_waits_through_running_states() -> None:
    clock = ManualClock()
    client = FakeComfyClient(statuses=("queued", "running", "running", "done"))
    adapter = ComfyUIAdapter(
        client, pinned=_PINNED, poll_interval_s=2.0, sleep=clock.sleep, clock=clock.clock
    )
    draft = adapter.collect(adapter.submit(adapter.lower(_bundle())))
    assert draft.runtime_stats["polls"] == 3
    assert draft.video_bytes.startswith(b"fake-wan-video:")
