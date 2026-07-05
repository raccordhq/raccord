"""WorldStore entity API and the embedding sync invariant (acceptance 4)."""

from pathlib import Path

import numpy as np
import pytest

from raccord.core.errors import (
    DuplicateError,
    EmptyReferencePackError,
    EntityNotFoundError,
    RaccordError,
    RuleNotFoundError,
    StateNotFoundError,
)
from raccord.world.ports import EMBEDDING_KINDS, Embedder, EmbeddingKind
from raccord.world.store import DEFAULT_STATE_NAME, WorldStore
from tests.world.fakes import (
    character_descriptor,
    location_descriptor,
    prop_descriptor,
    style_descriptor,
)

PNG_A = b"png-bytes-front-view"
PNG_B = b"png-bytes-profile-view"

Embedders = dict[EmbeddingKind, Embedder]


def _entity_with_pack(store: WorldStore, image_bytes: bytes = PNG_A) -> tuple[str, str]:
    entity = store.create_entity("Elena", character_descriptor())
    state = store.state_id(entity, DEFAULT_STATE_NAME)
    store.add_reference(entity, state, image_bytes, role="front")
    return entity, state


# --- entity API --------------------------------------------------------------


def test_create_entity_has_default_state(store: WorldStore) -> None:
    entity = store.create_entity("Elena", character_descriptor())
    snapshot = store.world().at("1.1").entity("Elena")
    assert snapshot.entity_id == entity
    assert snapshot.kind == "character"
    assert [state.name for state in snapshot.states] == [DEFAULT_STATE_NAME]
    assert snapshot.active_state().name == DEFAULT_STATE_NAME


def test_duplicate_entity_name_rejected(store: WorldStore) -> None:
    store.create_entity("Elena", character_descriptor())
    with pytest.raises(DuplicateError):
        store.create_entity("Elena", character_descriptor())


def test_duplicate_state_name_rejected(store: WorldStore) -> None:
    entity = store.create_entity("Elena", character_descriptor())
    with pytest.raises(DuplicateError):
        store.add_state(entity, DEFAULT_STATE_NAME)


def test_unknown_ids_raise(store: WorldStore) -> None:
    with pytest.raises(EntityNotFoundError):
        store.add_state("nope", "wet")
    with pytest.raises(EntityNotFoundError):
        store.entity_id("Nobody")
    entity = store.create_entity("Elena", character_descriptor())
    with pytest.raises(StateNotFoundError):
        store.add_reference(entity, "nope", PNG_A, role="front")


def test_state_must_belong_to_entity(store: WorldStore) -> None:
    elena = store.create_entity("Elena", character_descriptor())
    sword = store.create_entity("Sword", prop_descriptor())
    sword_state = store.state_id(sword, DEFAULT_STATE_NAME)
    with pytest.raises(StateNotFoundError):
        store.switch_state_at("4.2", elena, sword_state)


def test_update_descriptor_cannot_change_kind(store: WorldStore) -> None:
    entity = store.create_entity("Elena", character_descriptor())
    with pytest.raises(RaccordError):
        store.update_descriptor(entity, prop_descriptor())


def test_update_descriptor_replaces(store: WorldStore) -> None:
    entity = store.create_entity("Elena", character_descriptor(hair_color="#8b4513"))
    store.update_descriptor(entity, character_descriptor(hair_color="#101010"))
    snapshot = store.world().at("1.1").entity("Elena")
    assert snapshot.descriptor.model_dump()["hair"]["color_hex"] == "#101010"


def test_add_reference_lands_in_blobstore_and_snapshot(store: WorldStore) -> None:
    entity, state = _entity_with_pack(store, PNG_A)
    snapshot = store.world().at("1.1").entity("Elena")
    refs = snapshot.active_state().references
    assert len(refs) == 1
    assert refs[0].role == "front"
    assert store.blobs.get(store.blobs.put(PNG_A)) == PNG_A
    assert refs[0].blob_ref == store.blobs.put(PNG_A).sha256  # idempotent re-put, same ref


def test_rules_fold_into_snapshot(store: WorldStore) -> None:
    rule = store.add_rule("axis_of_action", {"scene": 4})
    snapshot = store.world().at("1.1")
    assert [r.rule_id for r in snapshot.rules] == [rule]
    store.retire_rule(rule)
    assert store.world().at("1.1").rules == ()


def test_double_retire_rejected_and_log_stays_foldable(store: WorldStore) -> None:
    """A second RuleRetired must never reach the append-only log — it would
    make every future fold raise, permanently poisoning the world view."""
    rule = store.add_rule("style_lock", {})
    store.retire_rule(rule)
    with pytest.raises(RuleNotFoundError):
        store.retire_rule(rule)
    assert sum(1 for event in store.events() if event.type == "rule_retired") == 1
    assert store.world().at("1.1").rules == ()  # world still folds


def test_lost_precheck_race_surfaces_as_duplicate_error(tmp_project: Path) -> None:
    """If another connection wins the name between pre-check and INSERT, the
    caller must still see DuplicateError, not raw sqlite3.IntegrityError."""
    with WorldStore(tmp_project) as winner:
        ids = (f"id-{i:04d}" for i in range(100))
        fired: list[bool] = []

        def racing_id_factory() -> str:
            if not fired:  # first call happens after the loser's pre-check
                fired.append(True)
                winner.create_entity("Elena", character_descriptor())
            return next(ids)

        with (
            WorldStore(tmp_project, id_factory=racing_id_factory) as loser,
            pytest.raises(DuplicateError),
        ):
            loser.create_entity("Elena", character_descriptor())


def test_location_and_style_descriptors_round_trip(store: WorldStore) -> None:
    store.create_entity("Harbor", location_descriptor())
    store.create_entity("Noir", style_descriptor())
    snapshot = store.world().at("1.1")
    assert snapshot.entity("Harbor").descriptor == location_descriptor()
    assert snapshot.entity("Harbor").kind == "location"
    assert snapshot.entity("Noir").descriptor == style_descriptor()
    assert snapshot.entity("Noir").kind == "style"


# --- acceptance 4: embedding staleness lifecycle -----------------------------


def test_compute_embeddings_fills_all_kinds(store: WorldStore, embedders: Embedders) -> None:
    _, state = _entity_with_pack(store)
    store.compute_embeddings(state, embedders)
    rows = store.embeddings_for_state(state)
    assert set(rows) == set(EMBEDDING_KINDS)
    for kind in EMBEDDING_KINDS:
        assert not rows[kind].stale
        assert rows[kind].model_id == f"fake-{kind}-v1"
        assert rows[kind].vector.dtype == np.float32
        # single-image pack: stored vector is exactly the embedder's output,
        # pinning the BLOB round-trip through tobytes/frombuffer
        assert np.array_equal(rows[kind].vector, embedders[kind].embed_image(PNG_A))
        assert rows[kind].vector.shape == (16,)


def test_multi_image_pack_embeds_as_the_mean(store: WorldStore, embedders: Embedders) -> None:
    entity, state = _entity_with_pack(store, PNG_A)
    store.add_reference(entity, state, PNG_B, role="profile")
    store.compute_embeddings(state, embedders)
    for kind in EMBEDDING_KINDS:
        embedder = embedders[kind]
        expected = np.stack([embedder.embed_image(PNG_A), embedder.embed_image(PNG_B)]).mean(
            axis=0, dtype=np.float32
        )
        stored = store.embeddings_for_state(state)[kind].vector
        assert stored.shape == (16,)
        assert np.array_equal(stored, expected)
        assert not np.array_equal(stored, embedder.embed_image(PNG_A))  # not first-image-only


def test_descriptor_edit_marks_stale_and_recompute_clears(
    store: WorldStore, embedders: Embedders
) -> None:
    entity, state = _entity_with_pack(store)
    store.compute_embeddings(state, embedders)
    store.update_descriptor(entity, character_descriptor(hair_color="#101010"))
    assert all(row.stale for row in store.embeddings_for_state(state).values())
    store.compute_embeddings(state, embedders)
    assert not any(row.stale for row in store.embeddings_for_state(state).values())


def test_pack_edit_marks_only_that_state_stale(store: WorldStore, embedders: Embedders) -> None:
    entity, default_state = _entity_with_pack(store)
    rain = store.add_state(entity, "rain-soaked")
    store.add_reference(entity, rain, PNG_B, role="profile")
    store.compute_embeddings(default_state, embedders)
    store.compute_embeddings(rain, embedders)

    store.add_reference(entity, rain, b"png-bytes-detail", role="detail")
    assert all(row.stale for row in store.embeddings_for_state(rain).values())
    assert not any(row.stale for row in store.embeddings_for_state(default_state).values())


def test_descriptor_edit_marks_all_states_stale(store: WorldStore, embedders: Embedders) -> None:
    entity, default_state = _entity_with_pack(store)
    rain = store.add_state(entity, "rain-soaked")
    store.add_reference(entity, rain, PNG_B, role="profile")
    store.compute_embeddings(default_state, embedders)
    store.compute_embeddings(rain, embedders)

    store.update_descriptor(entity, character_descriptor(hair_color="#101010"))
    assert all(row.stale for row in store.embeddings_for_state(default_state).values())
    assert all(row.stale for row in store.embeddings_for_state(rain).values())


def test_different_reference_bytes_give_different_vectors(
    store: WorldStore, embedders: Embedders
) -> None:
    entity, default_state = _entity_with_pack(store, PNG_A)
    rain = store.add_state(entity, "rain-soaked")
    store.add_reference(entity, rain, PNG_B, role="front")
    store.compute_embeddings(default_state, embedders)
    store.compute_embeddings(rain, embedders)

    for kind in EMBEDDING_KINDS:
        vec_default = store.embeddings_for_state(default_state)[kind].vector
        vec_rain = store.embeddings_for_state(rain)[kind].vector
        assert not np.array_equal(vec_default, vec_rain)


def test_identical_reference_bytes_give_identical_vectors(
    store: WorldStore, embedders: Embedders
) -> None:
    entity, default_state = _entity_with_pack(store, PNG_A)
    twin = store.add_state(entity, "twin")
    store.add_reference(entity, twin, PNG_A, role="front")
    store.compute_embeddings(default_state, embedders)
    store.compute_embeddings(twin, embedders)

    for kind in EMBEDDING_KINDS:
        assert np.array_equal(
            store.embeddings_for_state(default_state)[kind].vector,
            store.embeddings_for_state(twin)[kind].vector,
        )


def test_empty_pack_rejected(store: WorldStore, embedders: Embedders) -> None:
    entity = store.create_entity("Elena", character_descriptor())
    state = store.state_id(entity, DEFAULT_STATE_NAME)
    with pytest.raises(EmptyReferencePackError):
        store.compute_embeddings(state, embedders)


def test_missing_embedder_kind_rejected(store: WorldStore, embedders: Embedders) -> None:
    _, state = _entity_with_pack(store)
    partial: Embedders = {kind: emb for kind, emb in embedders.items() if kind != "identity"}
    with pytest.raises(RaccordError, match="identity"):
        store.compute_embeddings(state, partial)


# --- durability: every mutator must be committed, not just visible ----------


def test_everything_survives_close_and_reopen(tmp_project: Path, embedders: Embedders) -> None:
    """Each API call's effects must be durable across store close/reopen.

    Guards against dropped transactions: an uncommitted write is visible on
    the writing connection but rolled back on close, which same-connection
    tests cannot detect.
    """
    with WorldStore(tmp_project) as first:
        entity = first.create_entity("Elena", character_descriptor())
        state = first.state_id(entity, DEFAULT_STATE_NAME)
        first.add_reference(entity, state, PNG_A, role="front")
        rain = first.add_state(entity, "rain-soaked")
        first.switch_state_at("4.2", entity, rain)
        kept_rule = first.add_rule("axis_of_action", {"scene": 4})
        gone_rule = first.add_rule("style_lock", {})
        first.retire_rule(gone_rule)
        first.compute_embeddings(state, embedders)
        expected_events = first.events()
        expected_hash = first.world().at("4.2").snapshot_hash()

    with WorldStore(tmp_project) as reopened:
        assert reopened.events() == expected_events
        snapshot = reopened.world().at("4.2")
        assert snapshot.snapshot_hash() == expected_hash
        assert snapshot.entity("Elena").active_state_id == rain
        assert [r.rule_id for r in snapshot.rules] == [kept_rule]
        rows = reopened.embeddings_for_state(state)
        assert set(rows) == set(EMBEDDING_KINDS)
        assert not any(row.stale for row in rows.values())
