"""World.at: fold determinism (acceptance 1) and the two clocks (acceptance 2)."""

from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from raccord.core.errors import WorldVersionError
from raccord.core.hashing import canonical_json
from raccord.core.storypos import StoryPos
from raccord.world.events import (
    WORLD_EVENT_ADAPTER,
    EntityCreated,
    StateAdded,
    StateSwitchedAt,
    WorldEvent,
)
from raccord.world.store import DEFAULT_STATE_NAME, WorldStore
from raccord.world.view import World
from tests.world.fakes import character_descriptor, prop_descriptor

# --- acceptance 2: story-order state resolution + wall-clock versioning ----


def test_state_switch_respects_story_order(store: WorldStore) -> None:
    elena = store.create_entity("Elena", character_descriptor())
    default = store.state_id(elena, DEFAULT_STATE_NAME)
    rain = store.add_state(elena, "rain-soaked")
    store.switch_state_at("4.2", elena, rain)

    world = store.world()
    assert world.at("4.1").entity("Elena").active_state_id == default
    assert world.at("4.2").entity("Elena").active_state_id == rain
    assert world.at("4.2.1").entity("Elena").active_state_id == rain
    assert world.at("7.1").entity("Elena").active_state_id == rain
    assert world.at("1.1").entity("Elena").active_state_id == default


def test_later_switch_can_revert(store: WorldStore) -> None:
    elena = store.create_entity("Elena", character_descriptor())
    default = store.state_id(elena, DEFAULT_STATE_NAME)
    rain = store.add_state(elena, "rain-soaked")
    store.switch_state_at("4.2", elena, rain)
    store.switch_state_at("6.1", elena, default)

    world = store.world()
    assert world.at("5.1").entity("Elena").active_state_id == rain
    assert world.at("6.1").entity("Elena").active_state_id == default


def test_same_position_later_event_wins(store: WorldStore) -> None:
    elena = store.create_entity("Elena", character_descriptor())
    rain = store.add_state(elena, "rain-soaked")
    torn = store.add_state(elena, "jacket-torn")
    store.switch_state_at("4.2", elena, rain)
    store.switch_state_at("4.2", elena, torn)

    assert store.world().at("4.2").entity("Elena").active_state_id == torn


def test_older_world_version_ignores_newer_events(store: WorldStore) -> None:
    elena = store.create_entity("Elena", character_descriptor())
    default = store.state_id(elena, DEFAULT_STATE_NAME)
    rain = store.add_state(elena, "rain-soaked")
    version_before = store.head_version()
    store.switch_state_at("4.2", elena, rain)

    world = store.world()
    assert world.at("4.2").entity("Elena").active_state_id == rain
    old = world.at("4.2", world_version=version_before)
    assert old.entity("Elena").active_state_id == default
    assert old.world_version == version_before


def test_bogus_world_versions_rejected(store: WorldStore) -> None:
    store.create_entity("Elena", character_descriptor())
    version = store.head_version()
    world = store.world()
    from raccord.world.view import WorldVersion

    with pytest.raises(WorldVersionError):
        world.at("1.1", world_version=WorldVersion(version.event_count + 1, version.log_hash))
    with pytest.raises(WorldVersionError):
        world.at("1.1", world_version=WorldVersion(version.event_count, "0" * 64))


# --- acceptance 1: fold determinism (hypothesis) ----------------------------

_story_positions = st.builds(
    StoryPos,
    scene=st.integers(0, 6),
    shot=st.integers(0, 6),
    sub=st.integers(0, 2),
)


@st.composite
def _event_logs(draw: st.DrawFn) -> list[WorldEvent]:
    events: list[WorldEvent] = []
    state_ids: dict[str, list[str]] = {}
    n_entities = draw(st.integers(1, 3))
    for i in range(n_entities):
        entity_id = f"e{i}"
        events.append(
            EntityCreated(
                entity_id=entity_id,
                name=f"entity-{i}",
                descriptor=prop_descriptor(category=f"cat-{i}"),
            )
        )
        default_id = f"{entity_id}-s0"
        events.append(StateAdded(entity_id=entity_id, state_id=default_id, name="default"))
        ids = [default_id]
        for j in range(draw(st.integers(0, 2))):
            state_id = f"{entity_id}-s{j + 1}"
            events.append(StateAdded(entity_id=entity_id, state_id=state_id, name=f"alt-{j + 1}"))
            ids.append(state_id)
        state_ids[entity_id] = ids
    for _ in range(draw(st.integers(0, 6))):
        entity_id = draw(st.sampled_from(sorted(state_ids)))
        state_id = draw(st.sampled_from(state_ids[entity_id]))
        events.append(
            StateSwitchedAt(
                story_pos=draw(_story_positions), entity_id=entity_id, state_id=state_id
            )
        )
    return events


@settings(max_examples=50, deadline=None)
@given(
    events=_event_logs(),
    positions=st.lists(_story_positions, min_size=1, max_size=5, unique=True),
)
def test_world_at_is_deterministic(events: list[WorldEvent], positions: list[StoryPos]) -> None:
    world = World(events)
    forward = {pos: world.at(pos).snapshot_hash() for pos in positions}

    # Unrelated queries in a different order, on a fresh fold: same hashes.
    refolded = World(events)
    for pos in reversed(positions):
        assert refolded.at(pos).snapshot_hash() == forward[pos]

    # The log round-tripped through canonical JSON resolves identically.
    reparsed = [
        WORLD_EVENT_ADAPTER.validate_json(canonical_json(event.model_dump(mode="json")))
        for event in events
    ]
    reloaded = World(reparsed)
    for pos in positions:
        assert reloaded.at(pos).snapshot_hash() == forward[pos]
    assert reloaded.head_version == world.head_version


# --- wall clock never leaks into content -----------------------------------


def test_snapshot_hash_independent_of_wallclock_and_query_time(tmp_path: Path) -> None:
    def build(root: Path, timestamp: str) -> WorldStore:
        counter = iter(range(1_000))
        ws = WorldStore(
            root,
            clock=lambda: timestamp,
            id_factory=lambda: f"id-{next(counter):04d}",
        )
        elena = ws.create_entity("Elena", character_descriptor())
        rain = ws.add_state(elena, "rain-soaked")
        ws.switch_state_at("4.2", elena, rain)
        return ws

    with (
        build(tmp_path / "a", "2026-01-01T00:00:00+00:00") as store_a,
        build(tmp_path / "b", "2030-06-15T12:34:56+00:00") as store_b,
    ):
        assert store_a.head_version() == store_b.head_version()
        hash_a = store_a.world().at("4.2").snapshot_hash()
        hash_b = store_b.world().at("4.2").snapshot_hash()
        assert hash_a == hash_b
