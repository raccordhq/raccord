"""Compiler over a real store: shot scoping and story-time state resolution.

Guards the I4 heart of pass 1 with a populated world — more entities than the
shot casts, and a state switch before the shot's story position.
"""

import pytest

from raccord.compile.bundle import compile_bundle
from raccord.compile.defaults import load_family_defaults
from raccord.compile.models import ConditioningBundle
from raccord.core.errors import EntityNotFoundError
from raccord.world.store import DEFAULT_STATE_NAME, WorldStore
from tests.world.fakes import character_descriptor, prop_descriptor


def _compile_shot(store: WorldStore, shot_id: str) -> ConditioningBundle:
    shot = store.shot(shot_id)
    defaults = load_family_defaults("wan2.x")
    return compile_bundle(
        project_id="demo",
        shot=shot,
        world=store.world().at(shot.story_pos),
        profile=defaults.capabilities,
        defaults=defaults,
        registry=store.registry_rows("wan2.x"),
        attempt=0,
    )


def test_only_on_screen_entities_with_story_active_states(store: WorldStore) -> None:
    elena = store.create_entity("Elena", character_descriptor())
    sword = store.create_entity("Sword", prop_descriptor(category="sword"))
    store.create_entity("Lamp", prop_descriptor(category="lamp"))  # in world, NOT on shot
    elena_state = store.state_id(elena, DEFAULT_STATE_NAME)
    store.add_reference(elena, elena_state, b"front", role="front")
    rain = store.add_state(elena, "rain-soaked")
    store.add_reference(elena, rain, b"rain-front", role="front")
    store.switch_state_at("4.1", elena, rain)  # before the shot at 4.2
    store.register_model("wan2.x", "checkpoint", "wan-base", "a" * 64)

    shot_id = store.add_shot("4.2", [elena, sword], "close")
    bundle = _compile_shot(store, shot_id)

    # only the cast is conditioned: Elena + Sword, never Lamp
    joined = "\n".join(bundle.identity_blocks)
    assert "Elena" in joined
    assert "Sword" in joined
    assert "Lamp" not in joined

    # Elena resolves to her story-active state, not the default
    assert "rain-soaked" in joined
    rain_ref = store.blobs.put(b"rain-front")
    default_ref = store.blobs.put(b"front")
    picked = {ref.sha256 for ref in bundle.references}
    assert rain_ref.sha256 in picked
    assert default_ref.sha256 not in picked


def test_state_switch_after_shot_position_does_not_apply(store: WorldStore) -> None:
    elena = store.create_entity("Elena", character_descriptor())
    state = store.state_id(elena, DEFAULT_STATE_NAME)
    store.add_reference(elena, state, b"front", role="front")
    rain = store.add_state(elena, "rain-soaked")
    store.switch_state_at("5.1", elena, rain)  # AFTER the shot at 4.2
    store.register_model("wan2.x", "checkpoint", "wan-base", "a" * 64)

    shot_id = store.add_shot("4.2", [elena], "close")
    bundle = _compile_shot(store, shot_id)
    assert "(default)" in "\n".join(bundle.identity_blocks)
    assert "rain-soaked" not in "\n".join(bundle.identity_blocks)


def test_unknown_entity_on_hand_built_shot_rejected(store: WorldStore) -> None:
    from raccord.core.storypos import StoryPos
    from raccord.world.shots import Shot

    store.register_model("wan2.x", "checkpoint", "wan-base", "a" * 64)
    ghost_shot = Shot(
        shot_id="hand-built",
        story_pos=StoryPos(1, 1),
        entities=("ghost",),
        framing="wide",
    )
    defaults = load_family_defaults("wan2.x")
    with pytest.raises(EntityNotFoundError):
        compile_bundle(
            project_id="demo",
            shot=ghost_shot,
            world=store.world().at(ghost_shot.story_pos),
            profile=defaults.capabilities,
            defaults=defaults,
            registry=store.registry_rows("wan2.x"),
            attempt=0,
        )
