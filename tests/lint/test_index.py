"""StoreIndex: canonical vectors, entity kinds, sibling color statistics."""

import numpy as np
import pytest

from raccord.core.errors import EntityNotFoundError, NotFoundError, RaccordError
from raccord.lint.index import COLOR_SUMMARY_KEY, StoreIndex
from raccord.world.store import WorldStore
from tests.lint.fixtures import canonical_identity
from tests.lint.worldbuild import add_character, add_location
from tests.world.fakes import character_descriptor


def test_canonical_vector_round_trips_compute_embeddings(store: WorldStore) -> None:
    _, state_id = add_character(store, "Elena", "elena")
    index = StoreIndex(store)
    np.testing.assert_allclose(
        index.canonical_vector(state_id, "identity"), canonical_identity("elena"), rtol=1e-6
    )


def test_canonical_vector_refuses_missing_and_stale(store: WorldStore) -> None:
    entity_id, state_id = add_character(store, "Elena", "elena")
    index = StoreIndex(store)
    with pytest.raises(NotFoundError):
        index.canonical_vector("missing-state", "identity")
    # editing the descriptor marks embeddings stale; verifying against
    # outdated canon must be refused (sync invariant)
    store.update_descriptor(entity_id, character_descriptor(hair_color="#000000"))
    with pytest.raises(RaccordError, match="stale"):
        index.canonical_vector(state_id, "identity")


def test_entity_kind(store: WorldStore) -> None:
    entity_id, _ = add_character(store, "Elena", "elena")
    location_id, _ = add_location(store, "Alley", (20, 30, 40))
    index = StoreIndex(store)
    assert index.entity_kind(entity_id) == "character"
    assert index.entity_kind(location_id) == "location"
    with pytest.raises(EntityNotFoundError):
        index.entity_kind("missing")


def test_sibling_color_stats_average_passing_summaries(store: WorldStore) -> None:
    entity_id, _ = add_character(store, "Elena", "elena")
    shot_a = store.add_shot("4.1", [entity_id], "medium")
    shot_b = store.add_shot("4.2", [entity_id], "medium")
    shot_c = store.add_shot("4.3", [entity_id], "medium")
    take_a = store.record_take(shot_a, {}, b"video-a")
    take_b = store.record_take(shot_b, {}, b"video-b")
    take_c = store.record_take(shot_c, {}, b"video-c")
    store.record_verdict(take_a, "pass", {COLOR_SUMMARY_KEY: [1.0, 3.0]})
    store.record_verdict(take_b, "pass", {COLOR_SUMMARY_KEY: [3.0, 5.0]})
    store.record_verdict(take_c, "fail", {COLOR_SUMMARY_KEY: [99.0, 99.0]})

    index = StoreIndex(store)
    stats = index.sibling_color_stats(scene=4, exclude_shot_id="other")
    assert stats is not None
    assert stats.count == 2
    np.testing.assert_allclose(stats.mean, [2.0, 4.0])

    # excluding a shot removes its takes; passing verdicts without a color
    # summary contribute nothing
    only_b = index.sibling_color_stats(scene=4, exclude_shot_id=shot_a)
    assert only_b is not None and only_b.count == 1
    assert index.sibling_color_stats(scene=7, exclude_shot_id="other") is None
