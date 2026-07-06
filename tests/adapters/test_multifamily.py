"""M8: ltx2 and hunyuan families through the same ComfyUI adapter."""

import pytest
from pydantic import JsonValue

from raccord.adapters.comfyui import ComfyUIAdapter
from raccord.compile.bundle import compile_bundle
from raccord.compile.defaults import load_family_defaults
from raccord.compile.models import ChainFrame, ConditioningBundle
from raccord.core.errors import RaccordError
from raccord.core.ids import BlobRef
from raccord.core.storypos import StoryPos
from raccord.world.store import RegistryRow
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


def _pins(family: str) -> tuple[RegistryRow, ...]:
    return (checkpoint_row(family=family), lora_row("e1", family=family))


def _adapter(family: str) -> ComfyUIAdapter:
    return ComfyUIAdapter(FakeComfyClient(), family=family, pinned=_pins(family))


def _bundle(family: str) -> ConditioningBundle:
    pos = StoryPos(4, 2)
    elena = entity_snapshot("e1", "Elena", character_descriptor(), [(ref_hash("front"), "front")])
    defaults = load_family_defaults(family)
    return compile_bundle(
        project_id="demo",
        shot=make_shot(["e1"], pos),
        world=snapshot_for([elena], pos),
        profile=defaults.capabilities,
        defaults=defaults,
        registry=_pins(family),
        attempt=0,
    )


def _chained(bundle: ConditioningBundle) -> ConditioningBundle:
    """A hand-chained bundle (bypasses compile's supports_i2v guard)."""
    return bundle.model_copy(
        update={
            "chain_frame": ChainFrame(
                blob=BlobRef("c" * 64),
                source_take_id="take-parent",
                frame_offset_from_end=0,
                scored=True,
            )
        }
    )


def _walk_strings(node: JsonValue) -> list[str]:
    if isinstance(node, str):
        return [node]
    if isinstance(node, list):
        return [s for item in node for s in _walk_strings(item)]
    if isinstance(node, dict):
        return [s for value in node.values() for s in _walk_strings(value)]
    return []


def test_ltx2_t2v_routing_and_placeholder_coverage() -> None:
    job = _adapter("ltx2").lower(_bundle("ltx2"))
    assert job.template_id == "ltx2_t2v"
    assert [s for s in _walk_strings(job.graph) if s.startswith("$")] == []


def test_ltx2_chained_bundle_routes_to_i2v_template() -> None:
    bundle = _chained(_bundle("ltx2"))
    job = _adapter("ltx2").lower(bundle)
    assert job.template_id == "ltx2_i2v"
    assert bundle.chain_frame is not None
    assert bundle.chain_frame.blob.sha256 in _walk_strings(job.graph)


def test_hunyuan_t2v_routing() -> None:
    job = _adapter("hunyuan").lower(_bundle("hunyuan"))
    assert job.template_id == "hunyuan_t2v"
    assert [s for s in _walk_strings(job.graph) if s.startswith("$")] == []


def test_hunyuan_refuses_chained_bundle() -> None:
    adapter = _adapter("hunyuan")
    with pytest.raises(RaccordError, match="I2V"):
        adapter.lower(_chained(_bundle("hunyuan")))


def test_adapter_family_is_enforced_per_instance() -> None:
    with pytest.raises(RaccordError, match="wan2.x"):
        _adapter("ltx2").lower(_bundle("wan2.x"))


def test_capabilities_follow_the_family() -> None:
    ltx2 = _adapter("ltx2").capabilities()
    hunyuan = _adapter("hunyuan").capabilities()
    assert ltx2 == load_family_defaults("ltx2").capabilities
    assert hunyuan == load_family_defaults("hunyuan").capabilities
    assert ltx2.supports_i2v and not hunyuan.supports_i2v
    assert ltx2.reference_budget != load_family_defaults("wan2.x").capabilities.reference_budget


def test_identity_templates_differ_between_families() -> None:
    wan = _bundle("wan2.x").identity_blocks
    ltx2 = _bundle("ltx2").identity_blocks
    assert len(wan) == len(ltx2)
    assert all(w != x for w, x in zip(wan, ltx2, strict=True))
    assert all("Elena" in block for block in (*wan, *ltx2))
