"""PropPresenceCheck: missing props, spawned props, custody rules (M5)."""

import numpy as np
import pytest
from numpy.typing import NDArray

from raccord.core.errors import RaccordError
from raccord.core.storypos import StoryPos
from raccord.lint.index import StoreIndex
from raccord.lint.models import Box
from raccord.lint.props import PropPresenceCheck
from raccord.world.rules import PropCustody
from raccord.world.store import WorldStore
from tests.lint.fakes import FakeObjectDetector, FakeVideoReader
from tests.lint.fixtures import FixtureVideo, FrameSpec, ObjectSpec
from tests.lint.worldbuild import (
    PROP_PRESENCE_THRESHOLD,
    add_character,
    add_prop,
    contract_for,
)

GRAY = (90, 90, 90)
SWORD_BOX = Box(30, 10, 38, 30)


def _check(**kwargs: object) -> PropPresenceCheck:
    return PropPresenceCheck(FakeObjectDetector(), **kwargs)  # type: ignore[arg-type]


def _custody_elsewhere(store: WorldStore, prop_id: str, holder_id: str) -> str:
    """A custody span later in scene 4: shots at 4.1 must NOT show the prop."""
    return store.add_typed_rule(
        PropCustody(
            prop_entity=prop_id,
            holder_entity=holder_id,
            span=(StoryPos.parse("4.5"), StoryPos.parse("4.9")),
        )
    )


def _frames(video: FixtureVideo) -> list[NDArray[np.uint8]]:
    return list(FakeVideoReader().frames(video.video_bytes))


def _sword_video(present: list[bool]) -> FixtureVideo:
    return FixtureVideo(
        [
            FrameSpec(GRAY, objects=(ObjectSpec("sword", SWORD_BOX),) if here else ())
            for here in present
        ]
    )


def test_present_prop_passes(store: WorldStore) -> None:
    entity_id, _ = add_prop(store, "Sword", "sword")
    shot_id = store.add_shot("1.1", [entity_id], "medium")
    results = _check().run(
        _frames(_sword_video([True] * 30)), contract_for(store, shot_id), StoreIndex(store)
    )
    (result,) = results
    assert result.check_id == "prop_presence"
    assert result.failing_spans == ()
    assert result.score > PROP_PRESENCE_THRESHOLD
    assert "prop present" in result.diagnosis


def test_missing_span_is_localized_and_named(store: WorldStore) -> None:
    """M5 acceptance matrix: the diagnosis names the missing prop and span."""
    entity_id, _ = add_prop(store, "Sword", "sword")
    shot_id = store.add_shot("1.1", [entity_id], "medium")
    present = [True] * 60 + [False] * 20 + [True] * 20
    results = _check().run(
        _frames(_sword_video(present)), contract_for(store, shot_id), StoreIndex(store)
    )
    (result,) = results
    assert result.failing_spans == ((60, 80),)
    assert "missing prop" in result.diagnosis
    assert "Sword@default" in result.diagnosis
    assert "from frame 60 to 80" in result.diagnosis


def test_never_present_prop_fails_whole_clip(store: WorldStore) -> None:
    entity_id, _ = add_prop(store, "Sword", "sword")
    shot_id = store.add_shot("1.1", [entity_id], "medium")
    results = _check().run(
        _frames(_sword_video([False] * 20)), contract_for(store, shot_id), StoreIndex(store)
    )
    (result,) = results
    assert result.score == 0.0
    assert result.failing_spans == ((0, 20),)
    assert "missing prop" in result.diagnosis
    assert "never detected" in result.diagnosis


def test_spawned_prop_violates_custody(store: WorldStore) -> None:
    """Acceptance 1: outside its span the prop must not appear in the scene."""
    entity_id, _ = add_character(store, "Elena", "elena")
    prop_id, _ = add_prop(store, "Sword", "sword")
    rule_id = _custody_elsewhere(store, prop_id, entity_id)
    shot_id = store.add_shot("4.1", [entity_id], "medium")
    present = [False] * 10 + [True] * 10 + [False] * 20
    results = _check().run(
        _frames(_sword_video(present)), contract_for(store, shot_id), StoreIndex(store)
    )
    (result,) = results
    assert result.check_id == "prop_custody"
    assert result.subject_id == f"4:{rule_id}"
    assert result.failing_spans == ((10, 20),)
    assert "spawned prop sword from frame 10 to 20" in result.diagnosis


def test_respected_custody_passes(store: WorldStore) -> None:
    entity_id, _ = add_character(store, "Elena", "elena")
    prop_id, _ = add_prop(store, "Sword", "sword")
    _custody_elsewhere(store, prop_id, entity_id)
    shot_id = store.add_shot("4.1", [entity_id], "medium")
    results = _check().run(
        _frames(_sword_video([False] * 15)), contract_for(store, shot_id), StoreIndex(store)
    )
    (result,) = results
    assert result.failing_spans == ()
    assert "custody respected for sword" in result.diagnosis


ELENA_BOX = Box(8, 10, 20, 34)
MARCUS_BOX = Box(44, 10, 56, 34)
HELD_BY_ELENA = Box(18, 16, 24, 28)  # overlaps Elena's box
HELD_BY_MARCUS = Box(46, 16, 52, 28)  # inside Marcus's box, far from Elena


def _custody_here(store: WorldStore, prop_id: str, holder_id: str) -> str:
    """A custody span covering shots at 4.1–4.5: the holder must hold it."""
    return store.add_typed_rule(
        PropCustody(
            prop_entity=prop_id,
            holder_entity=holder_id,
            span=(StoryPos.parse("4.1"), StoryPos.parse("4.5")),
        )
    )


def _held_video(dagger_box: Box | None, count: int = 12) -> FixtureVideo:
    objects = (
        ObjectSpec("elena", ELENA_BOX),
        ObjectSpec("marcus", MARCUS_BOX),
    )
    return FixtureVideo(
        [
            FrameSpec(
                GRAY,
                objects=objects + ((ObjectSpec("dagger", dagger_box),) if dagger_box else ()),
            )
            for _ in range(count)
        ]
    )


def test_wrong_holder_inside_span_flagged(store: WorldStore) -> None:
    """Acceptance 1: the prop rides with the wrong character inside the span."""
    elena_id, _ = add_character(store, "Elena", "elena")
    marcus_id, _ = add_character(store, "Marcus", "marcus")
    dagger_id, _ = add_prop(store, "Dagger", "dagger")
    rule_id = _custody_here(store, dagger_id, elena_id)
    shot_id = store.add_shot("4.2", [elena_id, marcus_id], "medium")

    results = _check().run(
        _frames(_held_video(HELD_BY_MARCUS)), contract_for(store, shot_id), StoreIndex(store)
    )
    custody = [r for r in results if r.check_id == "prop_custody"]
    (result,) = custody
    assert result.subject_id == f"4:{rule_id}"
    assert result.failing_spans == ((0, 12),)
    assert "prop dagger away from holder elena from frame 0 to 12" in result.diagnosis


def test_right_holder_inside_span_passes(store: WorldStore) -> None:
    """Acceptance 1: the compliant fixture passes."""
    elena_id, _ = add_character(store, "Elena", "elena")
    marcus_id, _ = add_character(store, "Marcus", "marcus")
    dagger_id, _ = add_prop(store, "Dagger", "dagger")
    _custody_here(store, dagger_id, elena_id)
    shot_id = store.add_shot("4.2", [elena_id, marcus_id], "medium")

    results = _check().run(
        _frames(_held_video(HELD_BY_ELENA)), contract_for(store, shot_id), StoreIndex(store)
    )
    (result,) = [r for r in results if r.check_id == "prop_custody"]
    assert result.failing_spans == ()
    assert "custody respected for dagger" in result.diagnosis


def test_absent_prop_inside_span_owes_custody_nothing(store: WorldStore) -> None:
    """Required presence is prop_presence's job; custody judges the holder."""
    elena_id, _ = add_character(store, "Elena", "elena")
    dagger_id, _ = add_prop(store, "Dagger", "dagger")
    _custody_here(store, dagger_id, elena_id)
    shot_id = store.add_shot("4.2", [elena_id], "medium")

    results = _check().run(
        _frames(_held_video(None)), contract_for(store, shot_id), StoreIndex(store)
    )
    (result,) = [r for r in results if r.check_id == "prop_custody"]
    assert result.failing_spans == ()


def test_unserved_contracts_return_empty(store: WorldStore) -> None:
    entity_id, _ = add_character(store, "Elena", "elena")
    shot_id = store.add_shot("1.1", [entity_id], "close")
    results = _check().run(
        _frames(_sword_video([True] * 5)), contract_for(store, shot_id), StoreIndex(store)
    )
    assert results == ()


def test_empty_frames_raise(store: WorldStore) -> None:
    entity_id, _ = add_prop(store, "Sword", "sword")
    shot_id = store.add_shot("1.1", [entity_id], "medium")
    with pytest.raises(RaccordError, match="no frames"):
        _check().run([], contract_for(store, shot_id), StoreIndex(store))


def test_evidence_boxes_the_spawned_prop(store: WorldStore) -> None:
    entity_id, _ = add_character(store, "Elena", "elena")
    prop_id, _ = add_prop(store, "Sword", "sword")
    _custody_elsewhere(store, prop_id, entity_id)
    shot_id = store.add_shot("4.1", [entity_id], "medium")
    present = [False] * 10 + [True] * 10 + [False] * 10
    check = PropPresenceCheck(FakeObjectDetector(), evidence_store=store.blobs)
    results = check.run(
        _frames(_sword_video(present)), contract_for(store, shot_id), StoreIndex(store)
    )
    (result,) = results
    (frame_idx,) = result.evidence.keys()
    assert 10 <= frame_idx < 20
    assert store.blobs.get(result.evidence[frame_idx]).startswith(b"\x89PNG")


def test_short_flicker_is_wobble_not_span(store: WorldStore) -> None:
    """A sub-min_consecutive dropout dips the curve but opens no span."""
    entity_id, _ = add_prop(store, "Sword", "sword")
    shot_id = store.add_shot("1.1", [entity_id], "medium")
    present = [True] * 10 + [False] * 3 + [True] * 10
    results = _check().run(
        _frames(_sword_video(present)), contract_for(store, shot_id), StoreIndex(store)
    )
    (result,) = results
    assert result.failing_spans == ()
    assert float(result.per_frame[11]) == 0.0
