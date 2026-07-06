"""Store-backed world building shared by lint tests.

Tests may cross layers (only ``src`` is layered), so this module wires the
real M2 contract compiler to a real M1 store — the exact path the M4
orchestrator will run — with canonical vectors coming from
``compute_embeddings`` over fixture reference packs.
"""

from raccord.compile.contract import build_contract
from raccord.compile.defaults import load_family_defaults
from raccord.compile.models import ContinuityContract
from raccord.world.ports import EMBEDDING_KINDS, Embedder, EmbeddingKind
from raccord.world.store import WorldStore
from tests.lint.fakes import FakeReferenceEmbedder
from tests.lint.fixtures import (
    ref_color_bytes,
    ref_face_bytes,
    ref_object_bytes,
    ref_style_bytes,
)
from tests.world.fakes import (
    character_descriptor,
    location_descriptor,
    prop_descriptor,
    style_descriptor,
)

EMBEDDERS: dict[EmbeddingKind, Embedder] = {
    kind: FakeReferenceEmbedder(kind) for kind in EMBEDDING_KINDS
}

IDENTITY_THRESHOLD = load_family_defaults("wan2.x").thresholds["identity"]
COLOR_THRESHOLD = load_family_defaults("wan2.x").thresholds["color"]
APPEARANCE_THRESHOLD = load_family_defaults("wan2.x").thresholds["appearance"]
STYLE_THRESHOLD = load_family_defaults("wan2.x").thresholds["style"]
PROP_PRESENCE_THRESHOLD = load_family_defaults("wan2.x").thresholds["prop_presence"]
PROP_CUSTODY_THRESHOLD = load_family_defaults("wan2.x").thresholds["prop_custody"]


def add_character(
    store: WorldStore, name: str, face_id: str, state_name: str | None = None
) -> tuple[str, str]:
    """Create a character whose canon embeds to ``canonical_identity(face_id)``."""
    entity_id = store.create_entity(name, character_descriptor())
    if state_name is None:
        state_id = store.state_id(entity_id, "default")
    else:
        state_id = store.add_state(entity_id, state_name)
    store.add_reference(entity_id, state_id, ref_face_bytes(face_id), "front")
    store.compute_embeddings(state_id, EMBEDDERS)
    return entity_id, state_id


def add_location(store: WorldStore, name: str, rgb: tuple[int, int, int]) -> tuple[str, str]:
    """Create a location whose color signature is a solid frame of ``rgb``."""
    entity_id = store.create_entity(name, location_descriptor())
    state_id = store.state_id(entity_id, "default")
    store.add_reference(entity_id, state_id, ref_color_bytes(rgb), "front")
    store.compute_embeddings(state_id, EMBEDDERS)
    return entity_id, state_id


def add_prop(store: WorldStore, name: str, label: str) -> tuple[str, str]:
    """Create a prop whose canon embeds to ``canonical_appearance(label)``.

    The contract compiles the detection label from the entity name, so pass
    ``label == name.lower()`` unless the test exercises a mismatch.
    """
    entity_id = store.create_entity(name, prop_descriptor())
    state_id = store.state_id(entity_id, "default")
    store.add_reference(entity_id, state_id, ref_object_bytes(label), "front")
    store.compute_embeddings(state_id, EMBEDDERS)
    return entity_id, state_id


def add_style(store: WorldStore, name: str, style_id: str) -> tuple[str, str]:
    """Create a project style whose canon embeds to ``canonical_style(style_id)``."""
    entity_id = store.create_entity(name, style_descriptor())
    state_id = store.state_id(entity_id, "default")
    store.add_reference(entity_id, state_id, ref_style_bytes(style_id), "front")
    store.compute_embeddings(state_id, EMBEDDERS)
    return entity_id, state_id


def contract_for(store: WorldStore, shot_id: str) -> ContinuityContract:
    """Compile the shot's contract through the real M2 code path."""
    shot = store.shot(shot_id)
    world = store.world().at(shot.story_pos)
    return build_contract(shot, world, load_family_defaults("wan2.x"))
