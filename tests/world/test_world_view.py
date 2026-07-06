"""World.at: fold determinism (acceptance 1) and the two clocks (acceptance 2)."""

from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from raccord.core.errors import WorldVersionError
from raccord.core.hashing import canonical_json
from raccord.core.storypos import StoryPos
from raccord.world.descriptors import Descriptor
from raccord.world.events import (
    WORLD_EVENT_ADAPTER,
    DescriptorUpdated,
    EntityCreated,
    ReferenceAdded,
    RuleAdded,
    RuleRetired,
    StateAdded,
    StateSwitchedAt,
    WorldEvent,
)
from raccord.world.store import DEFAULT_STATE_NAME, WorldStore
from raccord.world.view import World
from tests.world.fakes import (
    character_descriptor,
    location_descriptor,
    prop_descriptor,
    style_descriptor,
)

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


def test_switches_are_isolated_per_entity(store: WorldStore) -> None:
    """A switch on one entity must never move any other entity's state."""
    elena = store.create_entity("Elena", character_descriptor())
    sword = store.create_entity("Sword", prop_descriptor())
    elena_default = store.state_id(elena, DEFAULT_STATE_NAME)
    sword_default = store.state_id(sword, DEFAULT_STATE_NAME)
    rain = store.add_state(elena, "rain-soaked")
    drawn = store.add_state(sword, "drawn")
    store.switch_state_at("4.2", elena, rain)

    world = store.world()
    for pos in ("1.1", "4.2", "9.9"):
        assert world.at(pos).entity("Sword").active_state_id == sword_default
    assert world.at("4.1").entity("Elena").active_state_id == elena_default
    assert world.at("4.2").entity("Elena").active_state_id == rain

    store.switch_state_at("6.1", sword, drawn)
    world = store.world()
    assert world.at("6.1").entity("Sword").active_state_id == drawn
    assert world.at("6.1").entity("Elena").active_state_id == rain
    assert world.at("5.9").entity("Sword").active_state_id == sword_default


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


# --- snapshot hashes are content-only ---------------------------------------


def test_snapshot_hash_depends_only_on_resolved_content(store: WorldStore) -> None:
    store.create_entity("Elena", character_descriptor())
    version_before = store.head_version()
    hash_before = store.world().at("1.1").snapshot_hash()

    rule = store.add_rule("style_lock", {})
    store.retire_rule(rule)  # no-op pair: history grew, resolved content did not

    world = store.world()
    assert store.head_version() != version_before  # provenance distinguishes
    assert world.at("1.1").snapshot_hash() == hash_before
    # different query positions that resolve identically hash identically
    assert world.at("9.9").snapshot_hash() == hash_before


# --- acceptance 1: fold determinism (hypothesis) ----------------------------

_story_positions = st.builds(
    StoryPos,
    scene=st.integers(0, 6),
    shot=st.integers(0, 6),
    sub=st.integers(0, 2),
)

_reference_roles = st.sampled_from(["front", "three_quarter", "profile", "full_body", "detail"])

_rule_params = st.dictionaries(
    st.sampled_from(["a", "b", "π"]),
    st.one_of(
        st.none(),
        st.booleans(),
        st.integers(-10, 10),
        st.floats(allow_nan=False, allow_infinity=False),
        st.text(max_size=5),
    ),
    max_size=3,
)


def _make_descriptor(kind_index: int, seed: int) -> Descriptor:
    if kind_index == 0:
        return prop_descriptor(category=f"cat-{seed}")
    if kind_index == 1:
        return character_descriptor()
    if kind_index == 2:
        return location_descriptor()
    return style_descriptor()


@st.composite
def _event_logs(draw: st.DrawFn) -> list[WorldEvent]:
    """Consistent logs exercising all seven event types and all four kinds."""
    events: list[WorldEvent] = []
    state_ids: dict[str, list[str]] = {}
    kind_of: dict[str, int] = {}
    n_entities = draw(st.integers(1, 3))
    for i in range(n_entities):
        entity_id = f"e{i}"
        kind_index = draw(st.integers(0, 3))
        kind_of[entity_id] = kind_index
        events.append(
            EntityCreated(
                entity_id=entity_id,
                name=f"entity-{i}",
                descriptor=_make_descriptor(kind_index, i),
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

    active_rules: list[str] = []
    rules_added = 0
    for _ in range(draw(st.integers(0, 8))):
        op = draw(st.sampled_from(["switch", "reference", "descriptor", "rule_add", "rule_retire"]))
        entity_id = draw(st.sampled_from(sorted(state_ids)))
        if op == "switch":
            events.append(
                StateSwitchedAt(
                    story_pos=draw(_story_positions),
                    entity_id=entity_id,
                    state_id=draw(st.sampled_from(state_ids[entity_id])),
                )
            )
        elif op == "reference":
            events.append(
                ReferenceAdded(
                    entity_id=entity_id,
                    state_id=draw(st.sampled_from(state_ids[entity_id])),
                    blob_ref=f"{len(events):064x}",
                    role=draw(_reference_roles),
                    note=draw(st.text(max_size=5)),
                )
            )
        elif op == "descriptor":
            events.append(
                DescriptorUpdated(
                    entity_id=entity_id,
                    descriptor=_make_descriptor(kind_of[entity_id], len(events)),
                )
            )
        elif op == "rule_add":
            rule_id = f"r{rules_added}"
            rules_added += 1
            events.append(RuleAdded(rule_id=rule_id, kind="k", params=draw(_rule_params)))
            active_rules.append(rule_id)
        elif active_rules:  # rule_retire, only when one is retirable
            index = draw(st.integers(0, len(active_rules) - 1))
            events.append(
                RuleRetired(
                    rule_id=active_rules.pop(index),
                    story_pos=draw(st.one_of(st.none(), _story_positions)),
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


@settings(max_examples=50, deadline=None)
@given(events=_event_logs(), pos=_story_positions)
def test_active_state_matches_reference_model(events: list[WorldEvent], pos: StoryPos) -> None:
    """Semantic oracle for I4 resolution, independent of the fold's own code:
    per entity, the latest switch at story_pos <= query wins (ties broken by
    log order); with no applicable switch, the first-added state applies."""
    snapshot = World(events).at(pos)
    first_state: dict[str, str] = {}
    applicable: dict[str, list[tuple[StoryPos, int, str]]] = {}
    for index, event in enumerate(events):
        if isinstance(event, StateAdded) and event.entity_id not in first_state:
            first_state[event.entity_id] = event.state_id
        if isinstance(event, StateSwitchedAt) and event.story_pos <= pos:
            applicable.setdefault(event.entity_id, []).append(
                (event.story_pos, index, event.state_id)
            )
    assert len(snapshot.entities) == len(first_state)
    for entity in snapshot.entities:
        switches = applicable.get(entity.entity_id, [])
        expected = max(switches)[2] if switches else first_state[entity.entity_id]
        assert entity.active_state_id == expected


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
