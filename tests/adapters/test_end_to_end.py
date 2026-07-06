"""Acceptance 4: toy world → compile → lower → fake backend → persisted take."""

from raccord.adapters.comfyui import ComfyUIAdapter
from raccord.compile.bundle import build_manifest, bundle_hash, compile_bundle
from raccord.compile.defaults import load_family_defaults
from raccord.compile.models import ConditioningBundle
from raccord.world.shots import Motion, Shot
from raccord.world.store import DEFAULT_STATE_NAME, WorldStore
from tests.adapters.fakes import FakeComfyClient
from tests.compile.fakes import FakeFrameExtractor
from tests.world.fakes import character_descriptor, style_descriptor


def _toy_world(store: WorldStore) -> str:
    elena = store.create_entity("Elena", character_descriptor())
    state = store.state_id(elena, DEFAULT_STATE_NAME)
    store.add_reference(elena, state, b"elena-front-png", role="front")
    store.add_reference(elena, state, b"elena-full-png", role="full_body")
    noir = store.create_entity("Noir", style_descriptor())
    store.register_model("wan2.x", "checkpoint", "wan2.1-t2v-14b", "a" * 64)
    store.register_model("wan2.x", "lora", "elena-id", "b" * 64, entity_id=elena, weight=0.8)
    return store.add_shot(
        "4.2", [elena, noir], "close", motion=Motion(move="push_in", speed="slow")
    )


def _compile(store: WorldStore, shot: Shot, attempt: int = 0) -> ConditioningBundle:
    defaults = load_family_defaults("wan2.x")
    return compile_bundle(
        project_id="demo",
        shot=shot,
        world=store.world().at(shot.story_pos),
        profile=defaults.capabilities,
        defaults=defaults,
        registry=store.registry_rows("wan2.x"),
        attempt=attempt,
    )


def test_compile_lower_render_persist_round_trip(store: WorldStore) -> None:
    shot_id = _toy_world(store)
    shot = store.shot(shot_id)
    bundle = _compile(store, shot)

    client = FakeComfyClient()
    adapter = ComfyUIAdapter(client, pinned=store.registry_rows("wan2.x"))
    job = adapter.lower(bundle)
    draft = adapter.collect(adapter.submit(job))
    manifest = build_manifest(
        shot, bundle, job.template_id, job.template_version, draft.backend_graph_hash
    )
    take_id = store.record_take(shot_id, manifest, draft.video_bytes)

    take = store.take(take_id)
    # the manifest carries every spec'd reproducibility field, losslessly
    assert set(take.manifest) == {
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
    assert take.manifest["bundle_hash"] == bundle_hash(bundle)
    assert take.manifest["backend_graph_hash"] == job.graph_hash
    assert take.manifest["seed"] == bundle.seed
    assert take.manifest["template_id"] == "wan_t2v"
    assert take.manifest["template_version"] == 2
    version = store.world().at(shot.story_pos).world_version
    assert take.manifest["world_version"] == {
        "event_count": version.event_count,
        "log_hash": version.log_hash,
    }
    assert take.manifest["sampler"] == bundle.sampler_params.model_dump(mode="json")
    assert take.manifest["model_hashes"] == [
        {
            "name": "wan2.1-t2v-14b",
            "role": "checkpoint",
            "entity_id": None,
            "content_hash": "a" * 64,
            "weight": 1.0,
        },
        {
            "name": "elena-id",
            "role": "lora",
            "entity_id": store.entity_id("Elena"),
            "content_hash": "b" * 64,
            "weight": 0.8,
        },
    ]
    assert store.blobs.get(take.output_blob) == draft.video_bytes
    assert len(client.queued) == 1

    # a second compile of the same shot reproduces the stored bundle hash
    assert bundle_hash(_compile(store, shot)) == take.manifest["bundle_hash"]


def test_chained_shot_lowers_to_i2v(store: WorldStore) -> None:
    shot_id = _toy_world(store)
    shot = store.shot(shot_id)
    bundle = _compile(store, shot)
    adapter = ComfyUIAdapter(FakeComfyClient(), pinned=store.registry_rows("wan2.x"))
    job = adapter.lower(bundle)
    draft = adapter.collect(adapter.submit(job))
    manifest = build_manifest(
        shot, bundle, job.template_id, job.template_version, draft.backend_graph_hash
    )
    parent_take_id = store.record_take(shot_id, manifest, draft.video_bytes)
    parent_take = store.take(parent_take_id)

    elena = store.entity_id("Elena")
    child_id = store.add_shot("4.3", [elena], "medium", parent_shot=shot_id)
    child = store.shot(child_id)
    defaults = load_family_defaults("wan2.x")
    child_bundle = compile_bundle(
        project_id="demo",
        shot=child,
        world=store.world().at(child.story_pos),
        profile=defaults.capabilities,
        defaults=defaults,
        registry=store.registry_rows("wan2.x"),
        attempt=0,
        blobs=store.blobs,
        parent_take=parent_take,
        parent_video=store.blobs.get(parent_take.output_blob),
        frame_extractor=FakeFrameExtractor(),
        frame_scorer=None,
    )
    assert child_bundle.chain_frame is not None
    assert child_bundle.chain_frame.scored is False  # acceptance 3, end to end
    assert child_bundle.chain_frame.source_take_id == parent_take_id

    child_job = adapter.lower(child_bundle)
    assert child_job.template_id == "wan_i2v"
    nodes = child_job.graph["nodes"]
    assert isinstance(nodes, dict)
    chain_node = nodes["10"]
    assert isinstance(chain_node, dict)
    chain_inputs = chain_node["inputs"]
    assert isinstance(chain_inputs, dict)
    assert chain_inputs["blob_hash"] == child_bundle.chain_frame.blob.sha256
