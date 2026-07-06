"""Read-side world view: fold the event log into an as-of snapshot.

Implements the two-clocks rule (I4): ``world_version`` selects a wall-clock
prefix of the event log, ``story_pos`` resolves which entity state is active
at that point in story order. Snapshots are immutable value objects whose
hash depends only on resolved content.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from pydantic import JsonValue

from raccord.core.errors import EntityNotFoundError, RaccordError, WorldVersionError
from raccord.core.hashing import canonical_json, content_hash
from raccord.core.storypos import StoryPos
from raccord.world.descriptors import Descriptor
from raccord.world.events import (
    DescriptorUpdated,
    EntityCreated,
    ReferenceAdded,
    RuleAdded,
    RuleRetired,
    StateAdded,
    StateSwitchedAt,
    WorldEvent,
)


@dataclass(frozen=True, slots=True)
class WorldVersion:
    """Wall-clock version of the world: (event count, event-log hash)."""

    event_count: int
    log_hash: str


@dataclass(frozen=True, slots=True)
class ReferenceSnapshot:
    """One reference image in a state's pack."""

    blob_ref: str
    role: str
    note: str


@dataclass(frozen=True, slots=True)
class StateSnapshot:
    """One entity state and its reference pack."""

    state_id: str
    name: str
    references: tuple[ReferenceSnapshot, ...]


@dataclass(frozen=True, slots=True)
class EntitySnapshot:
    """An entity resolved as of a story position."""

    entity_id: str
    name: str
    kind: str
    descriptor: Descriptor
    states: tuple[StateSnapshot, ...]
    active_state_id: str

    def active_state(self) -> StateSnapshot:
        """The state selected by story-order resolution."""
        for state in self.states:
            if state.state_id == self.active_state_id:
                return state
        raise RaccordError(f"active state {self.active_state_id!r} missing from snapshot")


@dataclass(frozen=True, slots=True)
class RuleSnapshot:
    """A rule active at the resolved world version."""

    rule_id: str
    kind: str
    params: dict[str, JsonValue]


@dataclass(frozen=True, slots=True)
class WorldSnapshot:
    """The world bible resolved at (story_pos, world_version)."""

    story_pos: StoryPos
    world_version: WorldVersion
    entities: tuple[EntitySnapshot, ...]
    rules: tuple[RuleSnapshot, ...]

    def entity(self, name: str) -> EntitySnapshot:
        """Look up an entity by name.

        Raises:
            EntityNotFoundError: If no entity has that name.
        """
        for entity in self.entities:
            if entity.name == name:
                return entity
        raise EntityNotFoundError(name)

    def snapshot_hash(self) -> str:
        """Content hash of the resolved snapshot.

        Depends ONLY on resolved content (entities and rules): two histories
        or two query positions that resolve to the same world hash the same.
        ``story_pos`` and ``world_version`` are provenance fields, not part
        of the hash.
        """
        return content_hash(self._as_dict())

    def _as_dict(self) -> dict[str, object]:
        return {
            "entities": [
                {
                    "entity_id": e.entity_id,
                    "name": e.name,
                    "kind": e.kind,
                    "descriptor": e.descriptor.model_dump(mode="json"),
                    "active_state_id": e.active_state_id,
                    "states": [
                        {
                            "state_id": s.state_id,
                            "name": s.name,
                            "references": [
                                {"blob_ref": r.blob_ref, "role": r.role, "note": r.note}
                                for r in s.references
                            ],
                        }
                        for s in e.states
                    ],
                }
                for e in sorted(self.entities, key=lambda e: e.entity_id)
            ],
            "rules": [
                {"rule_id": r.rule_id, "kind": r.kind, "params": r.params}
                for r in sorted(self.rules, key=lambda r: r.rule_id)
            ],
        }


def payload_of(event: WorldEvent) -> str:
    """Canonical JSON payload of an event — exactly the text the log stores."""
    return canonical_json(event.model_dump(mode="json")).decode("utf-8")


def version_of(payloads: Sequence[str]) -> WorldVersion:
    """World version of an event log: (count, hash over stored payloads).

    Hashing the stored canonical payload strings — not re-serialized event
    models — pins a version to the immutable log bytes, so versions recorded
    in take manifests stay valid even if event models later gain fields.
    """
    return WorldVersion(event_count=len(payloads), log_hash=content_hash(list(payloads)))


class World:
    """Immutable view over an event log; ``at()`` resolves as-of snapshots."""

    def __init__(self, events: Sequence[WorldEvent], payloads: Sequence[str] | None = None) -> None:
        """Wrap an event log.

        Args:
            events: The parsed events in append order.
            payloads: The stored canonical payload strings, parallel to
                ``events``. Defaults to re-serializing ``events`` (identical
                bytes for logs written by the current models).
        """
        self._events = tuple(events)
        self._payloads = (
            tuple(payloads) if payloads is not None else tuple(payload_of(e) for e in self._events)
        )
        if len(self._payloads) != len(self._events):
            raise RaccordError("events and payloads must have equal length")

    @property
    def head_version(self) -> WorldVersion:
        """Version of the full log this view was built from."""
        return version_of(self._payloads)

    def at(
        self,
        story_pos: StoryPos | str,
        world_version: WorldVersion | None = None,
    ) -> WorldSnapshot:
        """Resolve the world as of ``story_pos`` at ``world_version``.

        Args:
            story_pos: Story position (``StoryPos`` or ``"4.2"``-style text).
            world_version: Wall-clock version to reconstruct; defaults to
                head. Events past the version are ignored (I4).

        Raises:
            WorldVersionError: If ``world_version`` does not describe a
                prefix of this log.
        """
        pos = StoryPos.parse(story_pos) if isinstance(story_pos, str) else story_pos
        if world_version is None:
            events = self._events
            version = self.head_version
        else:
            if world_version.event_count > len(self._events):
                raise WorldVersionError(
                    f"version claims {world_version.event_count} events; "
                    f"log has {len(self._events)}"
                )
            events = self._events[: world_version.event_count]
            version = version_of(self._payloads[: world_version.event_count])
            if version.log_hash != world_version.log_hash:
                raise WorldVersionError("event-log hash mismatch for requested version")
        return _fold(events, pos, version)


class _EntityBuilder:
    def __init__(self, entity_id: str, name: str, descriptor: Descriptor) -> None:
        self.entity_id = entity_id
        self.name = name
        self.descriptor = descriptor
        self.state_names: dict[str, str] = {}
        self.state_order: list[str] = []
        self.references: dict[str, list[ReferenceSnapshot]] = {}


def _fold(events: Sequence[WorldEvent], pos: StoryPos, version: WorldVersion) -> WorldSnapshot:
    entities: dict[str, _EntityBuilder] = {}
    switches: list[tuple[StoryPos, int, str, str]] = []
    rules: dict[str, RuleSnapshot] = {}
    retirements: dict[str, StoryPos | None] = {}

    for index, event in enumerate(events):
        if isinstance(event, EntityCreated):
            if event.entity_id in entities:
                raise RaccordError(f"duplicate EntityCreated for {event.entity_id!r}")
            entities[event.entity_id] = _EntityBuilder(
                event.entity_id, event.name, event.descriptor
            )
        elif isinstance(event, DescriptorUpdated):
            _entity(entities, event.entity_id).descriptor = event.descriptor
        elif isinstance(event, StateAdded):
            builder = _entity(entities, event.entity_id)
            builder.state_names[event.state_id] = event.name
            builder.state_order.append(event.state_id)
            builder.references[event.state_id] = []
        elif isinstance(event, ReferenceAdded):
            builder = _entity(entities, event.entity_id)
            _known_state(builder, event.state_id)
            builder.references[event.state_id].append(
                ReferenceSnapshot(blob_ref=event.blob_ref, role=event.role, note=event.note)
            )
        elif isinstance(event, StateSwitchedAt):
            builder = _entity(entities, event.entity_id)
            _known_state(builder, event.state_id)
            switches.append((event.story_pos, index, event.entity_id, event.state_id))
        elif isinstance(event, RuleAdded):
            rules[event.rule_id] = RuleSnapshot(
                rule_id=event.rule_id, kind=event.kind, params=dict(event.params)
            )
        elif isinstance(event, RuleRetired):
            if event.rule_id not in rules:
                raise RaccordError(f"RuleRetired for unknown rule {event.rule_id!r}")
            if event.rule_id in retirements:
                raise RaccordError(f"RuleRetired twice for rule {event.rule_id!r}")
            retirements[event.rule_id] = event.story_pos
        else:  # pragma: no cover - the union is closed
            raise RaccordError(f"unknown event type: {type(event).__name__}")

    resolved = []
    for builder in entities.values():
        if not builder.state_order:
            raise RaccordError(f"entity {builder.entity_id!r} has no states")
        applicable = [
            (switch_pos, index, state_id)
            for switch_pos, index, entity_id, state_id in switches
            if entity_id == builder.entity_id and switch_pos <= pos
        ]
        if applicable:
            active_state_id = max(applicable, key=lambda t: (t[0], t[1]))[2]
        else:
            active_state_id = builder.state_order[0]
        resolved.append(
            EntitySnapshot(
                entity_id=builder.entity_id,
                name=builder.name,
                kind=builder.descriptor.kind,
                descriptor=builder.descriptor,
                states=tuple(
                    StateSnapshot(
                        state_id=state_id,
                        name=builder.state_names[state_id],
                        references=tuple(builder.references[state_id]),
                    )
                    for state_id in builder.state_order
                ),
                active_state_id=active_state_id,
            )
        )

    def rule_active(rule_id: str) -> bool:
        # Story-scoped retirement (M6, I4): retired-at-P rules stay active
        # strictly before P; a positionless retirement covers all positions.
        if rule_id not in retirements:
            return True
        retired_at = retirements[rule_id]
        return retired_at is not None and pos < retired_at

    return WorldSnapshot(
        story_pos=pos,
        world_version=version,
        entities=tuple(sorted(resolved, key=lambda e: e.entity_id)),
        rules=tuple(
            sorted(
                (rule for rule in rules.values() if rule_active(rule.rule_id)),
                key=lambda r: r.rule_id,
            )
        ),
    )


def _entity(entities: dict[str, _EntityBuilder], entity_id: str) -> _EntityBuilder:
    try:
        return entities[entity_id]
    except KeyError:
        raise RaccordError(f"event references unknown entity {entity_id!r}") from None


def _known_state(builder: _EntityBuilder, state_id: str) -> None:
    if state_id not in builder.state_names:
        raise RaccordError(
            f"event references unknown state {state_id!r} on entity {builder.entity_id!r}"
        )
