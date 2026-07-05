"""Shots, takes (I3 immutability), and the model registry."""

import pytest
from pydantic import JsonValue

from raccord.core.errors import DuplicateError, EntityNotFoundError, NotFoundError, RaccordError
from raccord.core.storypos import StoryPos
from raccord.world.shots import Motion
from raccord.world.store import WorldStore
from tests.world.fakes import character_descriptor

VIDEO = b"synthetic-video-bytes"


def test_add_shot_round_trips(store: WorldStore) -> None:
    elena = store.create_entity("Elena", character_descriptor())
    parent = store.add_shot("4.1", [elena], "wide")
    shot_id = store.add_shot(
        "4.2", [elena], "close", motion=Motion(move="push_in", speed="slow"), parent_shot=parent
    )
    shot = store.shot(shot_id)
    assert shot.shot_id == shot_id
    assert shot.story_pos == StoryPos(4, 2)
    assert shot.entities == (elena,)
    assert shot.framing == "close"
    assert shot.motion == Motion(move="push_in", speed="slow")
    assert shot.parent_shot == parent
    assert store.shot(parent).motion == Motion()  # closed-vocabulary default


def test_add_shot_validates_references(store: WorldStore) -> None:
    with pytest.raises(EntityNotFoundError):
        store.add_shot("1.1", ["nope"], "wide")
    elena = store.create_entity("Elena", character_descriptor())
    with pytest.raises(NotFoundError):
        store.add_shot("1.1", [elena], "wide", parent_shot="missing")
    with pytest.raises(DuplicateError):
        store.add_shot("1.1", [elena, elena], "wide")


def test_record_take_is_immutable_and_content_addressed(store: WorldStore) -> None:
    elena = store.create_entity("Elena", character_descriptor())
    shot_id = store.add_shot("1.1", [elena], "medium")
    manifest: dict[str, JsonValue] = {"bundle_hash": "b" * 64, "seed": 7}
    take_id = store.record_take(shot_id, manifest, VIDEO)

    take = store.take(take_id)
    assert take.shot_id == shot_id
    assert take.manifest == manifest
    assert store.blobs.get(take.output_blob) == VIDEO
    # no mutation API exists for takes
    public = {n for n in dir(WorldStore) if not n.startswith("_")}
    assert not any(n.startswith(("update_take", "delete_take", "remove_take")) for n in public)


def test_list_shots_orders_by_story_position(store: WorldStore) -> None:
    elena = store.create_entity("Elena", character_descriptor())
    late = store.add_shot("4.2", [elena], "wide")
    early = store.add_shot("1.1", [elena], "close")
    middle = store.add_shot("4.1", [elena], "medium")
    assert [s.shot_id for s in store.list_shots()] == [early, middle, late]


def test_takes_for_shot_in_insertion_order(store: WorldStore) -> None:
    elena = store.create_entity("Elena", character_descriptor())
    shot_id = store.add_shot("1.1", [elena], "close")
    other = store.add_shot("1.2", [elena], "close")
    first = store.record_take(shot_id, {"attempt": 1}, b"video-1")
    second = store.record_take(shot_id, {"attempt": 2}, b"video-2")
    store.record_take(other, {}, b"video-3")
    assert [t.take_id for t in store.takes_for_shot(shot_id)] == [first, second]
    with pytest.raises(NotFoundError):
        store.takes_for_shot("missing")


def test_record_take_requires_shot(store: WorldStore) -> None:
    with pytest.raises(NotFoundError):
        store.record_take("missing", {}, VIDEO)
    with pytest.raises(NotFoundError):
        store.take("missing")


def test_registry_round_trip_and_ordering(store: WorldStore) -> None:
    elena = store.create_entity("Elena", character_descriptor())
    store.register_model("wan2.x", "lora", "elena-identity", "c" * 64, entity_id=elena, weight=0.8)
    store.register_model("wan2.x", "checkpoint", "wan2.1-t2v", "a" * 64)
    store.register_model("other-family", "checkpoint", "other", "d" * 64)

    rows = store.registry_rows("wan2.x")
    assert [row.role for row in rows] == ["checkpoint", "lora"]  # deterministic order
    lora = rows[1]
    assert lora.entity_id == elena
    assert lora.weight == 0.8
    assert lora.content_hash == "c" * 64


def test_register_model_validates_entity(store: WorldStore) -> None:
    with pytest.raises(EntityNotFoundError):
        store.register_model("wan2.x", "lora", "ghost", "e" * 64, entity_id="missing")


def test_register_model_requires_real_hash(store: WorldStore) -> None:
    """An unpinned row would poison every later compile for the family."""
    with pytest.raises(RaccordError, match="content_hash"):
        store.register_model("wan2.x", "checkpoint", "unpinned", "")
    with pytest.raises(RaccordError, match="content_hash"):
        store.register_model("wan2.x", "checkpoint", "shorty", "abc123")


def test_register_model_rejects_same_name_reregistration(store: WorldStore) -> None:
    """Same (family, role, name, entity) twice would make manifests ambiguous."""
    store.register_model("wan2.x", "checkpoint", "wan-base", "a" * 64)
    with pytest.raises(DuplicateError):
        store.register_model("wan2.x", "checkpoint", "wan-base", "b" * 64)
    # a different binding of the same name is a different model
    elena = store.create_entity("Elena", character_descriptor())
    store.register_model("wan2.x", "lora", "wan-base", "c" * 64, entity_id=elena)
