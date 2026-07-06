"""M8 acceptance 1: multi-family work must not change wan behavior.

The hashes below were captured on the M2-era single-family adapter (commit
``ff5c76b``) for a fixed toy bundle. If generalizing the adapter to several
families changes them, wan lowering changed — reproducibility (I2) broke for
every existing wan take.
"""

from raccord.adapters.comfyui import ComfyUIAdapter
from raccord.compile.bundle import bundle_hash, compile_bundle
from raccord.compile.defaults import load_family_defaults
from raccord.compile.models import ConditioningBundle
from raccord.core.storypos import StoryPos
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

GOLDEN_BUNDLE_HASH = "ba5c13cba9f4dcd3fa01d1e7d1711e0f45270e0bac20ff28775b232b26b3b8fe"
GOLDEN_GRAPH_HASH = "739b3ecb1d27d08b47847813e9ac8664824e8344efc38b6bc8f86156005afc3e"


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
        registry=(checkpoint_row(), lora_row("e1", weight=0.8)),
        attempt=0,
    )


def test_wan_lowering_matches_m2_golden_hashes() -> None:
    bundle = _bundle()
    pinned = (checkpoint_row(), lora_row("e1", weight=0.8))
    job = ComfyUIAdapter(FakeComfyClient(), pinned=pinned).lower(bundle)
    assert bundle_hash(bundle) == GOLDEN_BUNDLE_HASH
    assert job.graph_hash == GOLDEN_GRAPH_HASH
    assert (job.template_id, job.template_version) == ("wan_t2v", 2)
