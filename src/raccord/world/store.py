"""WorldStore: L1 persistence — event log, projections, blobs, embeddings.

The append-only ``world_events`` log is the source of truth (fold it via
:meth:`WorldStore.world`); entity tables are head projections used for
validation and queries. Embeddings are derived data keyed by (state, kind)
with a ``stale`` flag maintained by the sync invariant: editing a descriptor
or a reference pack marks the affected states stale, ``compute_embeddings``
rebuilds and clears.
"""

import json
import re
import sqlite3
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import JsonValue

from raccord.core.errors import (
    DuplicateError,
    EmptyReferencePackError,
    EntityNotFoundError,
    NotFoundError,
    RaccordError,
    RuleNotFoundError,
    StateNotFoundError,
)
from raccord.core.hashing import canonical_json
from raccord.core.ids import new_ulid
from raccord.core.storypos import StoryPos
from raccord.world.blobstore import BlobRef, BlobStore
from raccord.world.db import open_db
from raccord.world.descriptors import Descriptor
from raccord.world.events import (
    WORLD_EVENT_ADAPTER,
    DescriptorUpdated,
    EntityCreated,
    ReferenceAdded,
    ReferenceRole,
    RuleAdded,
    RuleRetired,
    StateAdded,
    StateSwitchedAt,
    WorldEvent,
)
from raccord.world.ports import EMBEDDING_KINDS, Embedder, EmbeddingKind
from raccord.world.rules import Rule, rule_id_for, rule_params
from raccord.world.shots import Framing, Motion, Shot
from raccord.world.view import World, WorldVersion, payload_of

DEFAULT_STATE_NAME = "default"

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True, slots=True)
class TakeRecord:
    """An immutable render attempt as stored: manifest + output blob (I3)."""

    take_id: str
    shot_id: str
    manifest: dict[str, JsonValue]
    output_blob: BlobRef


VerdictClassification = Literal["pass", "pass_with_warnings", "repairable", "fail"]

VERDICT_CLASSIFICATIONS: tuple[VerdictClassification, ...] = (
    "pass",
    "pass_with_warnings",
    "repairable",
    "fail",
)

FeedbackAction = Literal["accept", "reject"]

FEEDBACK_ACTIONS: tuple[FeedbackAction, ...] = ("accept", "reject")


@dataclass(frozen=True, slots=True)
class VerdictRecord:
    """One immutable linter verdict for a take (re-verification appends)."""

    verdict_id: str
    take_id: str
    classification: VerdictClassification
    scores: dict[str, JsonValue]
    diagnosis: str


@dataclass(frozen=True, slots=True)
class FeedbackRecord:
    """One explicit human accept/reject decision against a verdict."""

    feedback_id: str
    verdict_id: str
    action: FeedbackAction
    note: str
    wallclock: str


@dataclass(frozen=True, slots=True)
class RuleRow:
    """One rule as projected: params plus retirement bookkeeping (M6).

    ``retired_at`` is the story position a scoped retirement cut the rule
    off at; ``None`` with ``retired=True`` means retired everywhere.
    """

    rule_id: str
    kind: str
    params: dict[str, JsonValue]
    retired: bool
    retired_at: StoryPos | None


@dataclass(frozen=True, slots=True)
class RegistryRow:
    """One pinned model in the registry (weights identified by content hash).

    ``source_path`` is where ``model scan`` found the weight file (M8);
    ``None`` for rows registered without one — ``model verify`` reports
    those as unverifiable.
    """

    model_id: str
    family: str
    role: str
    name: str
    content_hash: str
    entity_id: str | None
    weight: float
    capabilities: dict[str, JsonValue]
    source_path: str | None = None


@dataclass(frozen=True, eq=False, slots=True)
class EmbeddingRow:
    """One stored embedding for a (state, kind) pair."""

    state_id: str
    kind: EmbeddingKind
    vector: NDArray[np.float32]
    model_id: str
    stale: bool


class WorldStore:
    """Persistent world state for one project, rooted at ``<project>/.raccord``.

    Args:
        project_root: Project directory; the store lives in ``.raccord/``.
        clock: ISO-timestamp factory for event rows (tests/replays only).
        id_factory: Row-id factory (tests/replays only); defaults to ULIDs,
            the documented I7 exception in :mod:`raccord.core.ids`.
    """

    def __init__(
        self,
        project_root: Path,
        *,
        clock: Callable[[], str] | None = None,
        id_factory: Callable[[], str] | None = None,
    ) -> None:
        root = Path(project_root)
        (root / ".raccord").mkdir(parents=True, exist_ok=True)
        self._blobs = BlobStore(root)
        self._conn = open_db(root / ".raccord" / "world.db")
        self._clock = clock if clock is not None else _utc_now
        self._new_id = id_factory if id_factory is not None else new_ulid

    # -- lifecycle ---------------------------------------------------------

    def close(self) -> None:
        """Close the underlying database connection."""
        self._conn.close()

    def __enter__(self) -> "WorldStore":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    # -- reads -------------------------------------------------------------

    @property
    def blobs(self) -> BlobStore:
        """The project's content-addressed blob store."""
        return self._blobs

    def events(self) -> tuple[WorldEvent, ...]:
        """The full event log in append order."""
        rows = self._conn.execute("SELECT payload FROM world_events ORDER BY seq").fetchall()
        return tuple(WORLD_EVENT_ADAPTER.validate_json(row["payload"]) for row in rows)

    def world(self) -> World:
        """A read-side view over the current event log.

        The stored canonical payload strings ride along so world versions
        are pinned to the immutable log bytes, not to current model shapes.
        """
        rows = self._conn.execute("SELECT payload FROM world_events ORDER BY seq").fetchall()
        payloads = tuple(str(row["payload"]) for row in rows)
        events = tuple(WORLD_EVENT_ADAPTER.validate_json(payload) for payload in payloads)
        return World(events, payloads)

    def head_version(self) -> WorldVersion:
        """Version of the event log as of now (wall clock)."""
        return self.world().head_version

    def entity_id(self, name: str) -> str:
        """Id of the entity named ``name``.

        Raises:
            EntityNotFoundError: If no entity has that name.
        """
        row = self._conn.execute("SELECT id FROM entities WHERE name = ?", (name,)).fetchone()
        if row is None:
            raise EntityNotFoundError(name)
        return str(row["id"])

    def entity_kind(self, entity_id: str) -> str:
        """Kind of an entity (kinds are immutable after creation).

        Raises:
            EntityNotFoundError: If the entity does not exist.
        """
        return str(self._entity_row(entity_id)["kind"])

    def state_id(self, entity_id: str, state_name: str) -> str:
        """Id of the state named ``state_name`` on ``entity_id``.

        Raises:
            StateNotFoundError: If the entity has no such state.
        """
        self._entity_row(entity_id)
        row = self._conn.execute(
            "SELECT id FROM entity_states WHERE entity_id = ? AND name = ?",
            (entity_id, state_name),
        ).fetchone()
        if row is None:
            raise StateNotFoundError(f"{entity_id}/{state_name}")
        return str(row["id"])

    def embeddings_for_state(self, state_id: str) -> dict[EmbeddingKind, EmbeddingRow]:
        """All stored embeddings for a state, keyed by kind."""
        self._state_row(state_id)
        rows = self._conn.execute(
            "SELECT state_id, kind, vector, model_id, stale FROM embeddings WHERE state_id = ?",
            (state_id,),
        ).fetchall()
        result: dict[EmbeddingKind, EmbeddingRow] = {}
        for row in rows:
            kind: EmbeddingKind = row["kind"]
            result[kind] = EmbeddingRow(
                state_id=row["state_id"],
                kind=kind,
                vector=np.frombuffer(row["vector"], dtype=np.float32).copy(),
                model_id=row["model_id"],
                stale=bool(row["stale"]),
            )
        return result

    # -- entity API (each call appends events and updates projections) ------

    def create_entity(self, name: str, descriptor: Descriptor) -> str:
        """Create an entity with a ``"default"`` state; returns its id.

        Raises:
            DuplicateError: If an entity named ``name`` already exists.
        """
        row = self._conn.execute("SELECT id FROM entities WHERE name = ?", (name,)).fetchone()
        if row is not None:
            raise DuplicateError(f"entity name already exists: {name!r}")
        entity_id = self._new_id()
        state_id = self._new_id()
        try:
            with self._conn:
                self._conn.execute(
                    "INSERT INTO entities (id, kind, name, descriptor) VALUES (?, ?, ?, ?)",
                    (entity_id, descriptor.kind, name, _descriptor_json(descriptor)),
                )
                self._conn.execute(
                    "INSERT INTO entity_states (id, entity_id, name) VALUES (?, ?, ?)",
                    (state_id, entity_id, DEFAULT_STATE_NAME),
                )
                self._append(EntityCreated(entity_id=entity_id, name=name, descriptor=descriptor))
                self._append(
                    StateAdded(entity_id=entity_id, state_id=state_id, name=DEFAULT_STATE_NAME)
                )
        except sqlite3.IntegrityError as exc:
            # The friendly pre-check can lose a race against another
            # connection; the UNIQUE constraint is the real guard.
            raise DuplicateError(f"entity name already exists: {name!r}") from exc
        return entity_id

    def update_descriptor(self, entity_id: str, descriptor: Descriptor) -> None:
        """Replace an entity's descriptor; all its states' embeddings go stale.

        Raises:
            EntityNotFoundError: If the entity does not exist.
            RaccordError: If the new descriptor changes the entity's kind.
        """
        current = self._entity_row(entity_id)
        if current["kind"] != descriptor.kind:
            raise RaccordError(
                f"cannot change entity kind from {current['kind']!r} to {descriptor.kind!r}"
            )
        with self._conn:
            self._conn.execute(
                "UPDATE entities SET descriptor = ? WHERE id = ?",
                (_descriptor_json(descriptor), entity_id),
            )
            self._conn.execute(
                "UPDATE embeddings SET stale = 1 WHERE state_id IN "
                "(SELECT id FROM entity_states WHERE entity_id = ?)",
                (entity_id,),
            )
            self._append(DescriptorUpdated(entity_id=entity_id, descriptor=descriptor))

    def add_state(self, entity_id: str, name: str) -> str:
        """Add a state to an entity's state machine; returns the state id.

        Raises:
            EntityNotFoundError: If the entity does not exist.
            DuplicateError: If the entity already has a state named ``name``.
        """
        self._entity_row(entity_id)
        row = self._conn.execute(
            "SELECT id FROM entity_states WHERE entity_id = ? AND name = ?",
            (entity_id, name),
        ).fetchone()
        if row is not None:
            raise DuplicateError(f"state name already exists: {entity_id}/{name}")
        state_id = self._new_id()
        try:
            with self._conn:
                self._conn.execute(
                    "INSERT INTO entity_states (id, entity_id, name) VALUES (?, ?, ?)",
                    (state_id, entity_id, name),
                )
                self._append(StateAdded(entity_id=entity_id, state_id=state_id, name=name))
        except sqlite3.IntegrityError as exc:
            raise DuplicateError(f"state name already exists: {entity_id}/{name}") from exc
        return state_id

    def add_reference(
        self,
        entity_id: str,
        state_id: str,
        image_bytes: bytes,
        role: ReferenceRole,
        note: str = "",
    ) -> BlobRef:
        """Add a reference image to a state's pack; that state goes stale.

        The image lands in the blob store (content-addressed, write-once)
        and the event records only the blob ref.

        Raises:
            EntityNotFoundError: If the entity does not exist.
            StateNotFoundError: If the state is missing or belongs to a
                different entity.
        """
        self._owned_state_row(entity_id, state_id)
        ref = self._blobs.put(image_bytes)
        with self._conn:
            self._conn.execute(
                "INSERT INTO reference_images (id, state_id, blob_ref, role, note) "
                "VALUES (?, ?, ?, ?, ?)",
                (self._new_id(), state_id, ref.sha256, role, note),
            )
            self._conn.execute("UPDATE embeddings SET stale = 1 WHERE state_id = ?", (state_id,))
            self._append(
                ReferenceAdded(
                    entity_id=entity_id,
                    state_id=state_id,
                    blob_ref=ref.sha256,
                    role=role,
                    note=note,
                )
            )
        return ref

    def switch_state_at(self, story_pos: StoryPos | str, entity_id: str, state_id: str) -> None:
        """Record a story-time state switch (I4).

        Shots at or after ``story_pos`` in story order resolve the entity to
        ``state_id``.

        Raises:
            EntityNotFoundError: If the entity does not exist.
            StateNotFoundError: If the state is missing or belongs to a
                different entity.
        """
        pos = StoryPos.parse(story_pos) if isinstance(story_pos, str) else story_pos
        self._owned_state_row(entity_id, state_id)
        with self._conn:
            self._append(
                StateSwitchedAt(story_pos=pos, entity_id=entity_id, state_id=state_id),
                story_pos=pos,
            )

    def add_rule(self, kind: str, params: Mapping[str, JsonValue] | None = None) -> str:
        """Add a declarative continuity rule; returns the rule id.

        Escape hatch for rule kinds outside the typed union — typed rules
        (M6) go through :meth:`add_typed_rule`, which content-hashes the id.
        """
        return self._insert_rule(self._new_id(), kind, dict(params) if params is not None else {})

    def add_typed_rule(self, rule: Rule) -> str:
        """Add a typed rule (M6); returns its content-hashed id.

        Raises:
            DuplicateError: If the same declaration is already active — the
                content-hashed id makes an exact duplicate detectable.
        """
        return self._insert_rule(rule_id_for(rule), rule.kind, rule_params(rule))

    def _insert_rule(self, rule_id: str, kind: str, params: dict[str, JsonValue]) -> str:
        try:
            with self._conn:
                self._conn.execute(
                    "INSERT INTO rules (id, kind, params, retired) VALUES (?, ?, ?, 0)",
                    (rule_id, kind, canonical_json(params).decode("utf-8")),
                )
                self._append(RuleAdded(rule_id=rule_id, kind=kind, params=params))
        except sqlite3.IntegrityError as exc:
            raise DuplicateError(f"rule already exists: {rule_id}") from exc
        return rule_id

    def retire_rule(self, rule_id: str, story_pos: StoryPos | str | None = None) -> None:
        """Retire a rule, everywhere or from ``story_pos`` on (M6, I4).

        With a position, shots before it keep the rule and shots at/after
        it lose it; contracts already compiled are untouched either way
        (they pin a world version).

        Raises:
            RuleNotFoundError: If the rule does not exist or is already
                retired. The guard runs inside the write transaction, so a
                second ``RuleRetired`` event can never reach the append-only
                log (which would poison every future fold).
        """
        pos = StoryPos.parse(story_pos) if isinstance(story_pos, str) else story_pos
        with self._conn:
            cursor = self._conn.execute(
                "UPDATE rules SET retired = 1, retired_at = ? WHERE id = ? AND retired = 0",
                (str(pos) if pos is not None else None, rule_id),
            )
            if cursor.rowcount == 0:
                raise RuleNotFoundError(rule_id)
            self._append(RuleRetired(rule_id=rule_id, story_pos=pos), story_pos=pos)

    def list_rules(self) -> tuple[RuleRow, ...]:
        """All rules ever added (retired included), in insertion order."""
        rows = self._conn.execute(
            "SELECT id, kind, params, retired, retired_at FROM rules ORDER BY rowid"
        ).fetchall()
        return tuple(
            RuleRow(
                rule_id=row["id"],
                kind=row["kind"],
                params=json.loads(row["params"]),
                retired=bool(row["retired"]),
                retired_at=(
                    StoryPos.parse(row["retired_at"]) if row["retired_at"] is not None else None
                ),
            )
            for row in rows
        )

    # -- scene axis (M6: derived verification state, never bible content) ----

    def scene_axis(self, scene: int) -> dict[str, JsonValue] | None:
        """The frozen axis of action of a scene, or ``None`` if unestablished."""
        row = self._conn.execute("SELECT axis FROM scenes WHERE number = ?", (scene,)).fetchone()
        if row is None or row["axis"] is None:
            return None
        payload = json.loads(row["axis"])
        assert isinstance(payload, dict)
        return payload

    def establish_scene_axis(self, scene: int, payload: Mapping[str, JsonValue]) -> bool:
        """Freeze a scene's axis from its first passing take; write-once.

        Returns ``True`` when this call established the axis, ``False``
        when the scene already had one (the frozen axis always wins — the
        axis of a scene must never drift take-by-take).
        """
        encoded = canonical_json(dict(payload)).decode("utf-8")
        with self._conn:
            row = self._conn.execute(
                "SELECT id, axis FROM scenes WHERE number = ?", (scene,)
            ).fetchone()
            if row is None:
                self._conn.execute(
                    "INSERT INTO scenes (id, number, title, axis) VALUES (?, ?, '', ?)",
                    (self._new_id(), scene, encoded),
                )
                return True
            if row["axis"] is not None:
                return False
            self._conn.execute("UPDATE scenes SET axis = ? WHERE id = ?", (encoded, row["id"]))
            return True

    # -- embeddings (derived data; the third synchronized representation) ---

    def compute_embeddings(
        self, state_id: str, embedders: Mapping[EmbeddingKind, Embedder]
    ) -> None:
        """Fill identity/appearance/color_signature rows for a state.

        Each kind's vector is the mean of the per-reference embeddings from
        that kind's embedder, over the pack in insertion order. Clears the
        state's ``stale`` flag.

        Args:
            state_id: The state whose pack to embed.
            embedders: One embedder per embedding kind; all three kinds are
                required.

        Raises:
            StateNotFoundError: If the state does not exist.
            EmptyReferencePackError: If the state has no reference images.
            RaccordError: If an embedder is missing for some kind.
        """
        self._state_row(state_id)
        missing = [kind for kind in EMBEDDING_KINDS if kind not in embedders]
        if missing:
            raise RaccordError(f"missing embedders for kinds: {missing}")
        rows = self._conn.execute(
            "SELECT blob_ref FROM reference_images WHERE state_id = ? ORDER BY rowid",
            (state_id,),
        ).fetchall()
        if not rows:
            raise EmptyReferencePackError(state_id)
        images = [self._blobs.get(BlobRef(row["blob_ref"])) for row in rows]
        with self._conn:
            for kind in EMBEDDING_KINDS:
                embedder = embedders[kind]
                vectors = np.stack(
                    [np.asarray(embedder.embed_image(image), dtype=np.float32) for image in images]
                )
                vector = vectors.mean(axis=0, dtype=np.float32)
                self._conn.execute(
                    "INSERT INTO embeddings (state_id, kind, vector, model_id, stale) "
                    "VALUES (?, ?, ?, ?, 0) "
                    "ON CONFLICT (state_id, kind) DO UPDATE SET "
                    "vector = excluded.vector, model_id = excluded.model_id, stale = 0",
                    (state_id, kind, vector.tobytes(), embedder.model_id),
                )

    # -- script: shots -------------------------------------------------------

    def add_shot(
        self,
        story_pos: StoryPos | str,
        entities: Sequence[str],
        framing: Framing,
        motion: Motion | None = None,
        parent_shot: str | None = None,
    ) -> str:
        """Add a shot (intent only, never prompt text — I6); returns its id.

        Raises:
            EntityNotFoundError: If any referenced entity does not exist.
            NotFoundError: If ``parent_shot`` does not exist.
            DuplicateError: If an entity appears twice on the shot.
        """
        pos = StoryPos.parse(story_pos) if isinstance(story_pos, str) else story_pos
        if len(set(entities)) != len(entities):
            raise DuplicateError(f"duplicate entity ids on shot: {list(entities)!r}")
        for entity_id in entities:
            self._entity_row(entity_id)
        if parent_shot is not None:
            self.shot(parent_shot)
        shot_id = self._new_id()
        expected = canonical_json(list(entities)).decode("utf-8")
        motion_json = canonical_json((motion or Motion()).model_dump(mode="json")).decode("utf-8")
        with self._conn:
            self._conn.execute(
                "INSERT INTO shots (id, story_pos, expected, framing, motion_note, parent_shot) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (shot_id, str(pos), expected, framing, motion_json, parent_shot),
            )
        return shot_id

    def shot(self, shot_id: str) -> Shot:
        """Load a shot by id.

        Raises:
            NotFoundError: If the shot does not exist.
        """
        row = self._conn.execute(
            "SELECT id, story_pos, expected, framing, motion_note, parent_shot "
            "FROM shots WHERE id = ?",
            (shot_id,),
        ).fetchone()
        if row is None:
            raise NotFoundError(f"shot {shot_id!r}")
        return Shot(
            shot_id=row["id"],
            story_pos=StoryPos.parse(row["story_pos"]),
            entities=tuple(json.loads(row["expected"])),
            framing=row["framing"],
            motion=Motion.model_validate_json(row["motion_note"]),
            parent_shot=row["parent_shot"],
        )

    def list_shots(self) -> tuple[Shot, ...]:
        """All shots in story order (ties broken by insertion order)."""
        rows = self._conn.execute("SELECT id FROM shots ORDER BY rowid").fetchall()
        shots = [self.shot(row["id"]) for row in rows]
        shots.sort(key=lambda s: s.story_pos)
        return tuple(shots)

    # -- takes (immutable, I3) -----------------------------------------------

    def record_take(
        self, shot_id: str, manifest: Mapping[str, JsonValue], video_bytes: bytes
    ) -> str:
        """Persist an immutable take: manifest row + content-addressed output.

        There is no update or delete path for takes (I3).

        Raises:
            NotFoundError: If the shot does not exist.
        """
        self.shot(shot_id)
        output_ref = self._blobs.put(video_bytes)
        take_id = self._new_id()
        with self._conn:
            self._conn.execute(
                "INSERT INTO takes (id, shot_id, manifest, output_blob) VALUES (?, ?, ?, ?)",
                (
                    take_id,
                    shot_id,
                    canonical_json(dict(manifest)).decode("utf-8"),
                    output_ref.sha256,
                ),
            )
        return take_id

    def take(self, take_id: str) -> TakeRecord:
        """Load a take by id.

        Raises:
            NotFoundError: If the take does not exist.
        """
        row = self._conn.execute(
            "SELECT id, shot_id, manifest, output_blob FROM takes WHERE id = ?", (take_id,)
        ).fetchone()
        if row is None:
            raise NotFoundError(f"take {take_id!r}")
        return TakeRecord(
            take_id=row["id"],
            shot_id=row["shot_id"],
            manifest=json.loads(row["manifest"]),
            output_blob=BlobRef(row["output_blob"]),
        )

    def takes_for_shot(self, shot_id: str) -> tuple[TakeRecord, ...]:
        """All takes of a shot, oldest first.

        Raises:
            NotFoundError: If the shot does not exist.
        """
        self.shot(shot_id)
        rows = self._conn.execute(
            "SELECT id FROM takes WHERE shot_id = ? ORDER BY rowid", (shot_id,)
        ).fetchall()
        return tuple(self.take(row["id"]) for row in rows)

    # -- verdicts (append-only, I3; written by the M3 linter) ------------------

    def record_verdict(
        self,
        take_id: str,
        classification: VerdictClassification,
        scores: Mapping[str, JsonValue],
        diagnosis: str = "",
    ) -> str:
        """Persist an immutable verdict for a take; returns the verdict id.

        Re-verification appends a new row — there is no update or delete
        path, mirroring takes (I3). Acceptance stays a separate explicit
        human action recorded via :meth:`record_verdict_feedback`.

        Args:
            take_id: The judged take.
            classification: One of ``pass | pass_with_warnings | repairable
                | fail``.
            scores: Per-check scores and drift curves (JSON-serializable).
            diagnosis: Human-readable fault summary.

        Raises:
            NotFoundError: If the take does not exist.
            RaccordError: If ``classification`` is not a known value.
        """
        if classification not in VERDICT_CLASSIFICATIONS:
            raise RaccordError(
                f"unknown verdict classification {classification!r}; "
                f"expected one of {list(VERDICT_CLASSIFICATIONS)}"
            )
        self.take(take_id)
        verdict_id = self._new_id()
        with self._conn:
            self._conn.execute(
                "INSERT INTO verdicts (id, take_id, classification, scores, diagnosis) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    verdict_id,
                    take_id,
                    classification,
                    canonical_json(dict(scores)).decode("utf-8"),
                    diagnosis,
                ),
            )
        return verdict_id

    def verdicts_for_take(self, take_id: str) -> tuple[VerdictRecord, ...]:
        """All verdicts recorded for a take, oldest first.

        Raises:
            NotFoundError: If the take does not exist.
        """
        self.take(take_id)
        rows = self._conn.execute(
            "SELECT id, take_id, classification, scores, diagnosis "
            "FROM verdicts WHERE take_id = ? ORDER BY rowid",
            (take_id,),
        ).fetchall()
        return tuple(_verdict_record(row) for row in rows)

    def record_verdict_feedback(
        self, verdict_id: str, action: FeedbackAction, note: str = ""
    ) -> str:
        """Record a human accept/reject decision against a verdict.

        This is the M3 calibration hook: data only. Combined with the
        verdict's classification, these rows are the accept/override
        history that M5 calibrates thresholds from.

        Raises:
            NotFoundError: If the verdict does not exist.
            RaccordError: If ``action`` is not a known value.
        """
        if action not in FEEDBACK_ACTIONS:
            raise RaccordError(
                f"unknown feedback action {action!r}; expected one of {list(FEEDBACK_ACTIONS)}"
            )
        self._verdict_row(verdict_id)
        feedback_id = self._new_id()
        with self._conn:
            self._conn.execute(
                "INSERT INTO verdicts_feedback (id, verdict_id, action, note, wallclock) "
                "VALUES (?, ?, ?, ?, ?)",
                (feedback_id, verdict_id, action, note, self._clock()),
            )
        return feedback_id

    def feedback_for_verdict(self, verdict_id: str) -> tuple[FeedbackRecord, ...]:
        """All human feedback recorded against a verdict, oldest first.

        Raises:
            NotFoundError: If the verdict does not exist.
        """
        self._verdict_row(verdict_id)
        rows = self._conn.execute(
            "SELECT id, verdict_id, action, note, wallclock "
            "FROM verdicts_feedback WHERE verdict_id = ? ORDER BY rowid",
            (verdict_id,),
        ).fetchall()
        return tuple(
            FeedbackRecord(
                feedback_id=row["id"],
                verdict_id=row["verdict_id"],
                action=row["action"],
                note=row["note"],
                wallclock=row["wallclock"],
            )
            for row in rows
        )

    def feedback_history(self) -> tuple[tuple[FeedbackRecord, VerdictRecord], ...]:
        """Every feedback row joined to its verdict, oldest feedback first.

        The M5 calibration input: the full project accept/override history
        in the order humans gave it, each row paired with the verdict it
        judged (classification + per-check scores).
        """
        rows = self._conn.execute(
            "SELECT f.id AS f_id, f.verdict_id AS f_verdict_id, f.action AS f_action, "
            "f.note AS f_note, f.wallclock AS f_wallclock, "
            "v.id AS v_id, v.take_id AS v_take_id, v.classification AS v_classification, "
            "v.scores AS v_scores, v.diagnosis AS v_diagnosis "
            "FROM verdicts_feedback f JOIN verdicts v ON v.id = f.verdict_id "
            "ORDER BY f.rowid"
        ).fetchall()
        return tuple(
            (
                FeedbackRecord(
                    feedback_id=row["f_id"],
                    verdict_id=row["f_verdict_id"],
                    action=row["f_action"],
                    note=row["f_note"],
                    wallclock=row["f_wallclock"],
                ),
                VerdictRecord(
                    verdict_id=row["v_id"],
                    take_id=row["v_take_id"],
                    classification=row["v_classification"],
                    scores=json.loads(row["v_scores"]),
                    diagnosis=row["v_diagnosis"],
                ),
            )
            for row in rows
        )

    def passing_scene_verdicts(
        self, scene: int, exclude_shot_id: str | None = None
    ) -> tuple[VerdictRecord, ...]:
        """Latest verdicts of sibling takes in a scene that currently pass.

        For every take of every shot whose story position sits in ``scene``
        (optionally excluding one shot — typically the one being verified),
        the take's latest verdict is considered; it contributes iff it
        classifies as ``"pass"``. Feeds the color check's running sibling
        statistics. Order is deterministic: story position, then shot id,
        then take insertion order.
        """
        rows = self._conn.execute(
            "SELECT v.id, v.take_id, v.classification, v.scores, v.diagnosis, "
            "       s.id AS shot_id, s.story_pos, t.rowid AS take_row "
            "FROM verdicts v "
            "JOIN takes t ON t.id = v.take_id "
            "JOIN shots s ON s.id = t.shot_id "
            "ORDER BY v.rowid",
        ).fetchall()
        latest: dict[str, sqlite3.Row] = {}
        for row in rows:  # ordered by verdict insertion → last write wins
            latest[row["take_id"]] = row
        picked = [
            row
            for row in latest.values()
            if row["classification"] == "pass"
            and StoryPos.parse(row["story_pos"]).scene == scene
            and (exclude_shot_id is None or row["shot_id"] != exclude_shot_id)
        ]
        picked.sort(
            key=lambda row: (StoryPos.parse(row["story_pos"]), row["shot_id"], row["take_row"])
        )
        return tuple(_verdict_record(row) for row in picked)

    # -- model registry --------------------------------------------------------

    def register_model(
        self,
        family: str,
        role: str,
        name: str,
        content_hash: str,
        entity_id: str | None = None,
        weight: float = 1.0,
        capabilities: Mapping[str, JsonValue] | None = None,
        source_path: str | None = None,
    ) -> str:
        """Register a model (checkpoint/vae/text_encoder/lora/embedding).

        Weights are always pinned: ``content_hash`` must be a hex sha256 at
        registration time, and one (family, role, name, entity binding) can
        only be registered once — a silent same-name re-registration would
        make take manifests ambiguous (I2). ``source_path`` records where
        ``model scan`` found the weight file, for later ``model verify``.

        Raises:
            RaccordError: If ``content_hash`` is not a 64-char hex sha256.
            DuplicateError: If the same (family, role, name, entity_id) is
                already registered.
            EntityNotFoundError: If ``entity_id`` is given but unknown.
        """
        if not _SHA256_HEX_RE.match(content_hash):
            raise RaccordError(
                f"content_hash must be a hex sha256; got {content_hash!r} for {name!r}"
            )
        if entity_id is not None:
            self._entity_row(entity_id)
        row = self._conn.execute(
            "SELECT id FROM model_registry "
            "WHERE family = ? AND role = ? AND name = ? AND entity_id IS ?",
            (family, role, name, entity_id),
        ).fetchone()
        if row is not None:
            raise DuplicateError(f"model already registered: {family}/{role}/{name}")
        model_id = self._new_id()
        caps = canonical_json(dict(capabilities) if capabilities else {}).decode("utf-8")
        with self._conn:
            self._conn.execute(
                "INSERT INTO model_registry "
                "(id, family, role, content_hash, capabilities, name, entity_id, weight, "
                "source_path) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    model_id,
                    family,
                    role,
                    content_hash,
                    caps,
                    name,
                    entity_id,
                    weight,
                    source_path,
                ),
            )
        return model_id

    _REGISTRY_COLUMNS = (
        "id, family, role, content_hash, capabilities, name, entity_id, weight, source_path"
    )

    def registry_rows(self, family: str) -> tuple[RegistryRow, ...]:
        """All registry rows for a model family, in a deterministic order."""
        rows = self._conn.execute(
            f"SELECT {self._REGISTRY_COLUMNS} FROM model_registry "
            "WHERE family = ? ORDER BY role, name, id",
            (family,),
        ).fetchall()
        return tuple(_registry_row(row) for row in rows)

    def all_registry_rows(self) -> tuple[RegistryRow, ...]:
        """Every registry row across families, in a deterministic order (M8)."""
        rows = self._conn.execute(
            f"SELECT {self._REGISTRY_COLUMNS} FROM model_registry ORDER BY family, role, name, id"
        ).fetchall()
        return tuple(_registry_row(row) for row in rows)

    # -- internals -----------------------------------------------------------

    def _append(self, event: WorldEvent, story_pos: StoryPos | None = None) -> None:
        payload = payload_of(event)
        self._conn.execute(
            "INSERT INTO world_events (wallclock, story_pos, type, payload) VALUES (?, ?, ?, ?)",
            (self._clock(), str(story_pos) if story_pos is not None else None, event.type, payload),
        )

    def _entity_row(self, entity_id: str) -> sqlite3.Row:
        row = self._conn.execute(
            "SELECT id, kind, name FROM entities WHERE id = ?", (entity_id,)
        ).fetchone()
        if row is None:
            raise EntityNotFoundError(entity_id)
        return row  # type: ignore[no-any-return]

    def _verdict_row(self, verdict_id: str) -> sqlite3.Row:
        row = self._conn.execute("SELECT id FROM verdicts WHERE id = ?", (verdict_id,)).fetchone()
        if row is None:
            raise NotFoundError(f"verdict {verdict_id!r}")
        return row  # type: ignore[no-any-return]

    def _state_row(self, state_id: str) -> sqlite3.Row:
        row = self._conn.execute(
            "SELECT id, entity_id, name FROM entity_states WHERE id = ?", (state_id,)
        ).fetchone()
        if row is None:
            raise StateNotFoundError(state_id)
        return row  # type: ignore[no-any-return]

    def _owned_state_row(self, entity_id: str, state_id: str) -> sqlite3.Row:
        self._entity_row(entity_id)
        row = self._state_row(state_id)
        if row["entity_id"] != entity_id:
            raise StateNotFoundError(f"state {state_id!r} does not belong to {entity_id!r}")
        return row


def _registry_row(row: sqlite3.Row) -> RegistryRow:
    return RegistryRow(
        model_id=row["id"],
        family=row["family"],
        role=row["role"],
        name=row["name"],
        content_hash=row["content_hash"],
        entity_id=row["entity_id"],
        weight=row["weight"],
        capabilities=json.loads(row["capabilities"]),
        source_path=row["source_path"],
    )


def _verdict_record(row: sqlite3.Row) -> VerdictRecord:
    return VerdictRecord(
        verdict_id=row["id"],
        take_id=row["take_id"],
        classification=row["classification"],
        scores=json.loads(row["scores"]),
        diagnosis=row["diagnosis"],
    )


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _descriptor_json(descriptor: Descriptor) -> str:
    return canonical_json(descriptor.model_dump(mode="json")).decode("utf-8")
